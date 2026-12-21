import { useLayoutEffect, useRef, useState } from "react";
import { Check, CircleAlert, Cloud, Cpu, Globe, KeyRound, Loader2, Save, Trash2, Unplug } from "lucide-react";
import { motion } from "motion/react";
import { GlassSelect } from "@/components/liquid-glass/glass-select";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { bridge, isDesktopHost } from "@/lib/bridge";
import {
  API_DATA_NOTICE, apiAddressError, apiModelSummary, apiServiceHost, DEEPSEEK_ID_HINT, deepSeekFlashIdMistake,
  isDeepSeekFlash, isReasoningEffort, MODEL_PROTOCOLS, publicModelApi, reasoningOptions, redactModelText,
} from "@/lib/modelApi";
import type { ModelApiPayload, ModelApiStatus, ReasoningEffort } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";

type Draft = Pick<ModelApiStatus, "enabled" | "protocol" | "baseUrl" | "model"> & {
  flashEffort: ReasoningEffort;
  standardEffort: ReasoningEffort;
};

// Typing an address or model can temporarily change which options are available.
// Keep each selection independent until the user saves or discards the draft.
function createDraft(saved: ModelApiStatus): Draft {
  const { enabled, protocol, baseUrl, model, reasoningEffort } = saved;
  const flash = isDeepSeekFlash(saved);
  return {
    enabled, protocol, baseUrl, model,
    flashEffort: flash ? reasoningEffort : "auto",
    standardEffort: flash ? "high" : reasoningEffort,
  };
}

type Notice = { kind: "success" | "error"; text: string };
const protocols = [
  { value: "responses", label: MODEL_PROTOCOLS.responses.label },
  { value: "anthropic", label: MODEL_PROTOCOLS.anthropic.label },
] as const;
const labelClass = "block text-[12.5px] font-medium text-[var(--text-primary)]";

export function ModelApiSettings({ locked }: { locked: boolean }) {
  const { ready, environment, values, saveModelApi, modelApiSaving, setModelApiDirty } = useAppStore();
  const saved = publicModelApi(environment.modelApi);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [replacing, setReplacing] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [testing, setTesting] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const section = useRef<HTMLElement>(null);
  const addressInput = useRef<HTMLInputElement>(null);
  const modelInput = useRef<HTMLInputElement>(null);
  const keyInput = useRef<HTMLInputElement>(null);
  const [keyRevision, setKeyRevision] = useState(0);
  const disabled = locked || !ready || modelApiSaving || testing;
  const form = draft ?? createDraft(saved);
  const { enabled, protocol, baseUrl, model } = form;
  const flash = isDeepSeekFlash(form);
  const reasoningEffort = flash ? form.flashEffort : form.standardEffort;
  const wrongFlashId = enabled && deepSeekFlashIdMistake(form);
  const sameTarget = saved.protocol === protocol && saved.baseUrl === baseUrl.trim();
  const reuse = saved.hasKey && sameTarget && !replacing;
  const dirty = enabled !== saved.enabled ||
    (enabled && (!sameTarget || model.trim() !== saved.model || reasoningEffort !== saved.reasoningEffort || replacing));
  const localModeNotice = values.analysis_mode === "ultra" ? "切回本地会将超精细改为精细。" : "";
  const canClear = saved.hasKey || saved.invalid;
  const showActions = enabled || saved.enabled || canClear;
  const method = protocol === "responses" ? "/responses" : "/messages";

  // Only the pending flag leaves this view. Never mirror a draft key to the store.
  useLayoutEffect(() => {
    setModelApiDirty(dirty || confirmClear || testing);
    return () => setModelApiDirty(false);
  }, [dirty, confirmClear, testing, setModelApiDirty]);

  function actionHint() {
    if (locked) return "任务运行期间无法修改模型 API。";
    if (testing) return "正在测试文字、图片和结构化输出…";
    if (modelApiSaving) return "正在保存设置…";
    if (!enabled) {
      if (saved.invalid) return "清除后可重新配置 API。";
      return saved.enabled ? "保存后切回本地，保留配置和密钥。" + localModeNotice : "切回 API 可沿用已保存的配置。";
    }
    if (saved.hasKey && !sameTarget) return "协议或地址已变更，需重新填写密钥。";
    return dirty ? "修改尚未保存，保存后对新任务生效。" : "更改协议或地址后需重新填写密钥。";
  }

  function resetKey() {
    // Uncontrolled password field. Dispose of the input and its controller together.
    if (keyInput.current?.value) {
      keyInput.current.value = "";
      setKeyRevision((n) => n + 1);
    }
    setReplacing(false);
  }

  function change(patch: Partial<Draft>) {
    if (disabled) return;
    if (patch.baseUrl !== undefined || patch.protocol !== undefined || patch.enabled !== undefined) resetKey();
    setNotice(null);
    setConfirmClear(false);
    setDraft({ ...form, ...patch });
    if (patch.enabled) {
      requestAnimationFrame(() => section.current?.scrollIntoView({ block: "nearest" }));
    }
  }

  function chooseProtocol(next: Draft["protocol"]) {
    if (protocol === next) return;
    change({
      protocol: next,
      baseUrl: next === saved.protocol ? saved.baseUrl : MODEL_PROTOCOLS[next].baseUrl,
      model: next === saved.protocol ? saved.model : "",
    });
  }

  function fail(text: string, input: HTMLInputElement | null) {
    setNotice({ kind: "error", text });
    input?.focus();
    input?.dispatchEvent(new Event("invalid"));
  }

  async function submit(action: "save" | "clear" | "test") {
    if (disabled) return;
    const clearKey = action === "clear";
    const activate = enabled && !clearKey;
    const apiKey = activate ? keyInput.current?.value.trim() : "";
    if (activate) {
      const invalidAddress = apiAddressError(baseUrl.trim(), protocol);
      if (invalidAddress) return fail(invalidAddress, addressInput.current);
      if (!model.trim() || model.trim().length > 256) return fail("请填写模型 ID，最多 256 个字符。", modelInput.current);
      if (wrongFlashId) {
        modelInput.current?.focus();
        return;
      }
      if (!apiKey && !reuse) return fail(
        saved.hasKey && !sameTarget ? "协议或服务地址已更改，请重新填写 API Key。" : "请填写 API Key。",
        keyInput.current
      );
      if (apiKey && !/^[!-~]{1,8192}$/.test(apiKey)) return fail("API Key 不能包含空格、换行或非英文符号。", keyInput.current);
      if (apiKey && [baseUrl.trim(), model.trim()].some((value) =>
        value === apiKey || (apiKey.length >= 8 && value.includes(apiKey)))) {
        return fail("请仅在 API Key 栏填写密钥。", keyInput.current);
      }
    }

    const payload: ModelApiPayload = activate ? {
      enabled: true, protocol, baseUrl: baseUrl.trim(), model: model.trim(), reasoningEffort, ...(apiKey ? { apiKey } : {}),
    } : {
      // Disable/clear the saved target, never a partially edited one.
      enabled: false, protocol: saved.protocol, baseUrl: saved.baseUrl, model: saved.model, reasoningEffort: saved.reasoningEffort,
      ...(clearKey ? { clearKey: true } : {}),
    };
    setNotice(null);
    if (action === "test") {
      if (!activate) return;
      setTesting(true);
      try {
        const result = await bridge.test_model_api(payload);
        const message = result.ok ? result.message : result.error || result.message;
        const text = typeof message === "string" ? redactModelText(message, apiKey).trim() : "";
        setNotice(result.ok
          ? { kind: "success", text: text || "连接测试通过，服务端未返回参数确认信息。" }
          : { kind: "error", text: text || "连接测试失败，请检查协议、地址和模型设置。" });
      } catch {
        // A rejected bridge call may contain request headers or credentials.
        setNotice({ kind: "error", text: "未能完成连接测试，请检查工作台连接后重试。" });
      } finally {
        setTesting(false);
      }
      return;
    }
    resetKey();
    const error = await saveModelApi(payload);
    setConfirmClear(false);
    if (error) {
      if (apiKey) setReplacing(true);
      setNotice({ kind: "error", text: error });
      return;
    }
    setDraft(null);
    const modeChange = localModeNotice ? "分析模式已改为精细。" : "";
    setNotice({ kind: "success", text: clearKey ? "密钥已清除，当前使用本地模型。" + modeChange
      : !isDesktopHost() ? "仅在本页预览，未保存密钥。"
        : !activate ? "已切回本地，保留 API 配置和密钥。" + modeChange
          : apiKey && saved.hasKey ? "已更新密钥并启用 API。" : "设置已保存，API 已启用。" });
  }

  return (
    <section ref={section} aria-labelledby="model-api-title" aria-busy={modelApiSaving || testing}
      className="min-w-0 scroll-mb-[90px] space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-start gap-2.5">
          <Cloud aria-hidden className="mt-0.5 size-4 shrink-0 text-[var(--text-secondary)]" />
          <div className="min-w-0 space-y-0.5">
            <div className="flex flex-wrap items-center gap-2">
              <h3 id="model-api-title" className="text-[13.5px] font-semibold">模型 API</h3>
              {saved.hasKey && (
                <Badge tone={saved.enabled ? "success" : "neutral"} dot
                  className={cn("px-2 text-[11px]", saved.enabled && "text-[#065f46] dark:text-[var(--status-success)]")}>
                  {saved.enabled ? "当前使用" : "已停用"} · {isDesktopHost() ? "密钥已保存" : "仅预览"}
                </Badge>
              )}
            </div>
            <p role={saved.invalid ? "alert" : undefined}
              className={cn("text-[12px] [overflow-wrap:anywhere]", saved.invalid ? "text-[#991b1b] dark:text-[var(--status-danger)]" : "text-[var(--text-secondary)]")}>
              {saved.invalid ? "模型设置异常，请重新填写 API 配置，或清除密钥恢复本地模型。"
                : saved.enabled && !saved.hasKey ? "缺少密钥，请重新填写 API Key。"
                : saved.model ? apiModelSummary(saved) : enabled
                  ? "选择协议并填写服务商提供的模型 ID 和密钥。"
                  : "支持 OpenAI Responses 和 Anthropic Messages，启用 API 后可选超精细模式。"}
            </p>
          </div>
        </div>
        <SegmentedControl label="决策模型来源" size="sm" disabled={disabled}
          className="[&_[aria-checked=false]]:text-[var(--text-secondary)]"
          options={[{ value: "local", label: "本地" }, { value: "api", label: "API" }]}
          value={enabled ? "api" : "local"} onChange={(mode) => change({ enabled: mode === "api" })} />
      </div>

      {enabled && (
        <motion.div initial={{ opacity: 0, y: -3 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.16 }}
          className="space-y-2.5">
          <p className="flex items-start gap-2 rounded-[14px] bg-[var(--surface-subtle)] px-3 py-2 text-[12px] leading-relaxed text-[var(--text-secondary)]">
            <CircleAlert aria-hidden className="mt-0.5 size-3.5 shrink-0" />
            <span className="text-pretty">启用后，新建剪辑和自动配乐音效{API_DATA_NOTICE}</span>
          </p>
          <div className="grid min-w-0 grid-cols-[repeat(auto-fit,minmax(min(100%,300px),1fr))] gap-x-4 gap-y-2.5">
            <div className="min-w-0 space-y-1.5">
              <div className={labelClass}>接口协议</div>
              <SegmentedControl label="接口协议" size="sm" options={[...protocols]} value={protocol}
                onChange={chooseProtocol} disabled={disabled}
                className="[&_[role=radio]]:px-2.5 [&_[aria-checked=false]]:text-[var(--text-secondary)]" />
            </div>
            <div className="min-w-0 space-y-1.5">
              <div className="flex flex-wrap items-baseline gap-x-2">
                <label className={labelClass} htmlFor="model-api-url">服务地址</label>
                <span className="text-[11.5px] text-[var(--text-secondary)]">HTTPS 或本机回环 HTTP</span>
              </div>
              <Input id="model-api-url" ref={addressInput} disabled={disabled} type="url" value={baseUrl}
                autoComplete="off" spellCheck={false} placeholder={MODEL_PROTOCOLS[protocol].baseUrl}
                aria-describedby="model-api-address-hint"
                leadingIcon={<Globe />} inputClassName="text-[13px]! text-ellipsis focus:text-clip"
                onValueChange={(baseUrl) => change({ baseUrl })} />
            </div>
            <div className={cn("grid min-w-0 items-end gap-2.5",
              flash ? "grid-cols-[minmax(0,1fr)_10.25rem]" : "grid-cols-[minmax(0,1fr)_7rem]")}>
              <div className="min-w-0 space-y-1.5">
                <label className={labelClass} htmlFor="model-api-id">模型 ID</label>
                <Input id="model-api-id" ref={modelInput} disabled={disabled} value={model}
                  className={flash ? "gap-1! px-2.5!" : undefined}
                  aria-invalid={wrongFlashId} aria-describedby={wrongFlashId ? "model-api-id-hint" : undefined}
                  autoComplete="off" spellCheck={false} placeholder="支持图像输入的模型"
                  leadingIcon={<Cpu />} inputClassName="text-[13px]! text-ellipsis focus:text-clip" onValueChange={(model) => change({ model })} />
              </div>
              <GlassSelect key={flash ? "flash" : "standard"} label={<span className={labelClass}>思考强度</span>} value={reasoningEffort}
                tempo="quick" options={reasoningOptions(flash, reasoningEffort)} disabled={disabled}
                onValueChange={(next) => {
                  if (isReasoningEffort(next, flash)) change(flash ? { flashEffort: next } : { standardEffort: next });
                }}
                className="w-full! min-w-0 gap-1.5! [&_[data-glass-host]]:h-10! [&_[data-glass-host]]:px-3! [&_[data-glass-host]]:text-[13px]!" />
            </div>
            <div className="min-w-0 space-y-1.5">
              <label className={labelClass} htmlFor="model-api-key">API Key</label>
              <div className="flex min-w-0 items-center gap-2">
                <Input key={keyRevision} id="model-api-key" ref={keyInput} type="password" autoComplete="new-password"
                  spellCheck={false} autoCapitalize="off" disabled={disabled} readOnly={reuse}
                  className="min-w-0 flex-1" leadingIcon={<KeyRound />}
                  inputClassName="text-[13px]! [&::-ms-reveal]:hidden"
                  placeholder={reuse ? (isDesktopHost() ? "已保存，留空沿用" : "仅在本页预览") : saved.hasKey ? "请填写新密钥" : "填写 API Key"}
                  onValueChange={() => { setReplacing(true); setNotice(null); setConfirmClear(false); }} />
                {sameTarget && saved.hasKey && (
                  <Button size="sm" disabled={disabled} onClick={() => {
                    setNotice(null);
                    setConfirmClear(false);
                    if (replacing) resetKey();
                    else {
                      setReplacing(true);
                      requestAnimationFrame(() => keyInput.current?.focus());
                    }
                  }}>{replacing ? "取消更换" : "更换密钥"}</Button>
                )}
              </div>
            </div>
          </div>
          {wrongFlashId && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p id="model-api-id-hint" role="status" className="min-w-0 flex-1 basis-56 text-[12px] leading-relaxed text-[var(--text-secondary)]">
                {DEEPSEEK_ID_HINT}
              </p>
              <Button type="button" variant="subtle" size="sm" disabled={disabled}
                onClick={() => change({ model: "deepseek-flash" })}>改用 deepseek-flash</Button>
            </div>
          )}
          <div className="text-[11.5px] leading-relaxed text-[var(--text-secondary)]">
            <p id="model-api-address-hint">域名后自动补上 /v1{method}，自定义路径后补上 {method}，完整端点保持原样。</p>
            <p>输入和输出长度由服务端决定。长回答可能增加耗时和费用。
              {protocol === "anthropic" && apiServiceHost(baseUrl) === "api.anthropic.com" &&
                "工作台会向 Anthropic 官方查询该模型的最大输出长度。"}</p>
            {flash && (
              <p>按任务分配时，整集画面、剪点复核、音效与配乐使用 Low，对白差异核对直接回答。固定 Max 可能增加费用。</p>
            )}
            <p>{flash ? "「服务默认」不传档位，官方默认会思考。要关闭思考，请选「关闭思考」。" : "选 Off 时不传思考档位。"}
              测试连接只用示例文字和图片检查结构化输出，不保存设置。</p>
          </div>
        </motion.div>
      )}

      {(showActions || notice || locked) && (
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
          <div className={cn("min-w-0 flex-[1_1_210px] text-[12px] leading-relaxed text-[var(--text-secondary)]", notice && "basis-full")}>
            {confirmClear ? (
              <p role="alert">清除密钥和 API 配置并切回本地？下次使用需重新填写。{localModeNotice}</p>
            ) : notice ? (
              <p role={notice.kind === "error" ? "alert" : "status"} className="flex items-start gap-1.5">
                {notice.kind === "error"
                  ? <CircleAlert aria-hidden className="mt-0.5 size-4 shrink-0 text-[var(--status-danger)]" />
                  : <Check aria-hidden className="mt-0.5 size-4 shrink-0 text-[var(--status-success)]" />}
                <span className={cn("min-w-0 whitespace-pre-wrap [overflow-wrap:anywhere]", notice.kind === "error" && "text-[#991b1b] dark:text-[var(--status-danger)]")}>{notice.text}</span>
              </p>
            ) : actionHint()}
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-2">
            {confirmClear ? (
              <>
                <Button size="sm" disabled={disabled} onClick={() => setConfirmClear(false)}>取消</Button>
                <Button size="sm" disabled={disabled} variant="danger" onClick={() => submit("clear")}>
                  <Trash2 aria-hidden />确认清除
                </Button>
              </>
            ) : (
              <>
                {enabled && (
                  <Button size="sm" variant="subtle" disabled={disabled} onClick={() => submit("test")}>
                    {testing ? <Loader2 aria-hidden className="motion-safe:animate-spin" /> : <Unplug aria-hidden />}
                    {testing ? "测试中" : "测试连接"}
                  </Button>
                )}
                {canClear && (
                  <Button size="sm" variant="subtle" disabled={disabled} onClick={() => {
                    setNotice(null);
                    setConfirmClear(true);
                  }}><Trash2 aria-hidden />清除密钥</Button>
                )}
                {dirty && (draft || replacing) && (
                  <Button size="sm" disabled={disabled} onClick={() => {
                    resetKey();
                    setDraft(null);
                    setNotice(null);
                  }}>撤销修改</Button>
                )}
                {(enabled || (saved.enabled && !saved.invalid)) && (
                  <Button size="sm" variant="primary" disabled={disabled || (!dirty && saved.hasKey)}
                    onClick={() => submit("save")}>
                    {modelApiSaving ? <Loader2 aria-hidden className="motion-safe:animate-spin" /> : <Save aria-hidden />}
                    {!enabled ? "保存并切回本地" : saved.enabled ? "保存设置" : "保存并启用"}
                  </Button>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
