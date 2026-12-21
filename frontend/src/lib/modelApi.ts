import type { AnalysisMode, ModelApiPayload, ModelApiStatus, ReasoningEffort } from "./types";

export const MODEL_PROTOCOLS = {
  responses: { label: "OpenAI Responses", baseUrl: "https://api.openai.com/v1" },
  anthropic: { label: "Anthropic Messages", baseUrl: "https://api.anthropic.com/v1" },
};

export const API_DATA_NOTICE = "仅向所选服务发送授权范围内必要的剧本片段、台词和抽帧图像。语音识别在本地完成，不发送原声、音乐或整集视频。";

const EFFORT_LABELS = {
  off: "Off", low: "Low", medium: "Medium", high: "High", xhigh: "XHigh", max: "Max",
};

const FLASH_EFFORT_LABELS: Record<ReasoningEffort, string> = {
  auto: "按任务分配（推荐）", none: "关闭思考", max: "固定 Max", high: "固定 High", low: "固定 Low", off: "服务默认",
  medium: "Medium（按 High）", xhigh: "XHigh（按 High）",
};

type ApiTarget = Pick<ModelApiStatus, "protocol" | "baseUrl" | "model">;

function isDeepSeekResponses({ protocol, baseUrl }: ApiTarget) {
  // Match the raw authority before URL normalization. Only the scheme and host are case-insensitive.
  const endpoint = /^https:\/\/api\.deepseek\.com(?::443)?(\/.*)?$/i.exec(baseUrl.trim().replace(/\/+$/, ""));
  return protocol === "responses" && !!endpoint && ["", "/v1", "/responses", "/v1/responses"].includes(endpoint[1] ?? "");
}

export function isDeepSeekFlash(api: ApiTarget) {
  return api.model.trim() === "deepseek-flash" && isDeepSeekResponses(api);
}

export function isReasoningEffort(value: unknown, flash: boolean): value is ReasoningEffort {
  return typeof value === "string" && Object.hasOwn(flash ? FLASH_EFFORT_LABELS : EFFORT_LABELS, value);
}

export function reasoningOptions(flash: boolean, selected: ReasoningEffort) {
  return Object.entries(flash ? FLASH_EFFORT_LABELS : EFFORT_LABELS)
    .filter(([value]) => !flash || value === selected || (value !== "medium" && value !== "xhigh"))
    .map(([value, label]) => ({ value, label }));
}

// The desktop bridge returns public summaries. Remove common credential forms
// defensively before displaying, buffering or copying diagnostics.
export function redactModelText(text: string, draftKey?: string) {
  const safe = draftKey ? text.replaceAll(draftKey, "••••") : text;
  return safe
    .replace(/(?:["']?(?:authorization|x-api-key|api[ _-]?key|access_token|token|密钥)["']?\s*[:=：]\s*)[^\r\n]*/gi, "[凭据已隐藏]")
    .replace(/\bBearer\s+\S+|\bsk-[a-z0-9_-]{6,}/gi, "[凭据已隐藏]");
}

// Copy only the public fields, including for replies from older desktop bridges.
export function publicModelApi(status?: ModelApiStatus): ModelApiStatus {
  const protocol = status?.protocol === "anthropic" ? "anthropic" : "responses";
  const address = typeof status?.baseUrl === "string" ? status.baseUrl.trim() : "";
  const model = typeof status?.model === "string" ? status.model.trim() : "";
  const flash = status?.protocol === "responses" && isDeepSeekFlash({ protocol, baseUrl: address, model });
  const reasoningEffort = status?.reasoningEffort ?? (flash ? "auto" : "high");
  const invalid = status?.invalid === true || !isReasoningEffort(reasoningEffort, flash) ||
    Boolean((status?.enabled || status?.hasKey) && (status.protocol !== protocol || !model || apiAddressError(address, protocol)));
  return {
    enabled: status?.enabled === true,
    protocol,
    baseUrl: (!invalid && address) || MODEL_PROTOCOLS[protocol].baseUrl,
    model: invalid ? "" : model,
    reasoningEffort: invalid ? "high" : reasoningEffort,
    hasKey: status?.hasKey === true && !invalid,
    invalid,
  };
}

export function sameModelTarget(a: ModelApiStatus, b: ModelApiPayload) {
  return a.protocol === b.protocol && a.baseUrl.replace(/\/+$/, "") === b.baseUrl.trim().replace(/\/+$/, "") &&
    a.model === b.model.trim() && a.reasoningEffort === b.reasoningEffort;
}

export function canUseUltra(api?: ModelApiStatus) {
  return Boolean(api?.enabled && api.hasKey && !api.invalid);
}

export function deepSeekFlashIdMistake(api: ApiTarget) {
  return api.model.trim().toLowerCase() === "deepseek-v4.1-flash" && isDeepSeekResponses(api);
}

export const DEEPSEEK_ID_HINT = "DeepSeek 官方接口的 V4.1 Flash 模型 ID 请填 deepseek-flash。保存后对新任务生效。";

export function modelBlockReason(api: ModelApiStatus | undefined, mode: AnalysisMode) {
  if (api?.invalid || (api?.enabled && !api.hasKey)) return "请在「环境与高级」重新配置模型 API 或清除密钥。";
  if (api?.enabled && deepSeekFlashIdMistake(api)) return DEEPSEEK_ID_HINT;
  if (mode === "ultra" && !canUseUltra(api)) return "超精细需要启用 API，请先启用或改选均衡、精细。";
  return "";
}

export function apiServiceHost(baseUrl: string) {
  try {
    return new URL(baseUrl).host;
  } catch {
    return "";
  }
}

export function effortSummary(api: ModelApiStatus) {
  const level = api.reasoningEffort;
  if (isDeepSeekFlash(api)) {
    if (level === "auto") return "按任务分配";
    if (level === "off") return "服务默认（会思考）";
    return FLASH_EFFORT_LABELS[level];
  }
  if (level === "auto" || level === "none") return "档位不可用";
  return level === "off" ? "不传思考档位" : "请求 " + EFFORT_LABELS[level];
}

export function apiModelSummary(api: ModelApiStatus) {
  return [MODEL_PROTOCOLS[api.protocol].label, api.model, effortSummary(api), apiServiceHost(api.baseUrl)].filter(Boolean).join(" · ");
}

export function apiAddressError(address: string, protocol: ModelApiStatus["protocol"]) {
  try {
    const url = new URL(address);
    if (!/^https?:\/\/[^/]/i.test(address) || !url.hostname || url.port === "0" || /[^!-~]|\\/.test(address)) {
      return "请填写有效的 HTTPS 地址，本机回环地址也可使用 HTTP。";
    }
    if (url.username || url.password || /^https?:\/\/[^/]*@/i.test(address) || /[?#]/.test(address)) {
      return "请移除地址中的账号、密码、查询参数和片段。密钥只填在 API Key 一栏。";
    }
    if (url.protocol === "http:" && !/^http:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:\/|$)/i.test(address)) {
      return "请使用 HTTPS。仅 localhost、127.0.0.1 和 [::1] 可用 HTTP。";
    }
    const path = address.replace(/\/+$/, "");
    const method = protocol === "responses" ? "/responses" : "/messages";
    if (/(?:\/responses|\/messages|\/chat\/completions)$/.test(path) && !path.endsWith(method)) {
      return "地址与协议不匹配，请填写基础地址或以 " + method + " 结尾的端点。";
    }
    return "";
  } catch {
    return "请填写有效的 HTTPS 服务地址，可用基础地址或完整端点。";
  }
}

// Bridge exceptions and validation messages may quote the submitted request.
// Show actionable hints without ever echoing the original text.
export function apiSaveError(message = "", target?: ApiTarget) {
  if (/思考|reasoning/i.test(message) && target && isDeepSeekFlash(target)) {
    return "当前思考档位不可用，请改选其他档位或「服务默认」。";
  }
  if (message.includes("DeepSeek 官方接口") && message.includes("deepseek-flash")) return DEEPSEEK_ID_HINT;
  if (/思考|reasoning/i.test(message)) return "当前思考档位不可用，请选择服务支持的档位或 Off。";
  if (/任务完成后|运行中|任务正在|任务运行|busy/i.test(message)) return "请等剪辑或配乐音效任务完成后再更改模型 API。";
  if (/正在关闭/.test(message)) return "工作台正在关闭，请下次打开后再保存。";
  if (/写入权限|无写入|没有写权限/.test(message)) return "无法保存模型 API 配置，请检查便携目录的写入权限。";
  if (/加密/.test(message)) return "无法使用 Windows 加密保存 API Key。请检查当前用户环境。";
  if (/无法读取密钥/.test(message)) return "当前 Windows 用户无法读取密钥，请更换密钥并重新保存。";
  if (/无法读取模型 API 设置/.test(message)) return "无法读取模型 API 设置，请重新保存或清除密钥。";
  if (/重新填写 API Key/.test(message)) return "更换协议或服务地址后，请重新填写 API Key。";
  if (/地址|端点|https?|base.?url/i.test(message)) return "保存失败，请检查服务地址与所选协议是否匹配。";
  if (/模型\s*ID|model.?id/i.test(message)) return "保存失败，请检查模型 ID。";
  if (/密钥|api.?key/i.test(message)) return "密钥保存失败，请重新填写 API Key 后再试。";
  return "保存失败，请检查设置并确认桌面工作台已更新。";
}
