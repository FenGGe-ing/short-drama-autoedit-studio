"""Safe API diagnostics. Only fixed error codes are interpreted when reopening a job."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import model_api
else:
    import model_api


LOG_NAME = "模型请求测时.jsonl"
_ACTIONS = {
    "episode_overview": "整集画面与剧情", "episode_review": "集中复核剪点",
    "episode_sound": "整集音效与转场", "episode_music": "整集配乐分段",
    "camera_decision": "镜头取舍", "camera_detail": "画面细节复核", "action_match": "动作定位",
    "picture_cutaway": "反应镜头复核", "interior_choice": "镜内停顿复核", "object_continuity": "道具连续性",
    "heard_variants": "对白差异核对", "script_links": "跨集伏笔", "story_focus": "剧情重点",
    "story_contrast": "剧情转折", "music_sections": "配乐分段", "music_locations": "配乐换场",
    "music_narrative": "配乐剧情分析", "music_cues": "配乐落点", "sound_spots": "音效落点",
    "timeline_sound_spots": "时间线音效落点", "connection_test": "连接测试",
}
_SENT_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
_HINTS = {
    "revoked": "授权已撤销，服务已停用或密钥已清除。",
    "credential": "无法验证外接授权，请重新保存密钥。",
    "profile_changed": "任务与当前 API 设置不一致，请恢复原协议、地址、模型和思考档位。旧任务请选择不传档位。",
    "redirect": "服务要求重定向，已阻止跳转。请直接填写最终接口地址。",
    "auth": "请检查 API Key 和模型访问权限。",
    "quota": "请求受限，请检查额度或稍后重试。",
    "service": "服务暂时不可用，请稍后重试。",
    "network": "连接失败或请求超时，请检查网络和服务地址。",
    "request": "请求被服务拒绝，请检查服务地址、协议和模型 ID。",
    "model_id": "服务未识别模型 ID，请核对服务商的调用名称和模型权限。",
    "deepseek_id": model_api.DEEPSEEK_ID_HINT,
    "input": "仅支持文字和本地抽帧图片，已拦截其他输入。",
    "input_size": "请求超出服务的大小限制，本次图文判断需复核。",
    "context": "输入或生成内容超过服务端的上下文窗口，未采纳判断。请选用上下文更长的模型。",
    "tokens_required": "该服务要求指定输出上限。请使用支持默认输出长度的接口，或使用 Anthropic 官方 Messages 接口。",
    "model_maximum": "未能获取 Anthropic 官方模型的最大输出长度，请检查模型 ID 和模型信息读取权限。",
    "image": "服务不支持或无法读取图片，画面判断需复核。请选择支持图文输入的模型。",
    "effort": "服务不支持所选思考档位，请改选支持的档位或选择不传档位。",
    "effort_mismatch": "服务端返回的档位与请求不符，未采纳判断。请检查模型支持的档位。",
    "format": "服务不支持所需的结构化输出，请检查模型或接口的 JSON Schema 支持。",
    "output_config": "服务不接受输出配置，请检查思考档位与 JSON 结构化输出支持。",
    "refusal": "模型拒答或内容被过滤，未采纳判断，请复核。",
    "length": "服务端报告回答已截断，未采纳判断，请复核。",
    "reasoning_limit": "思考已用完服务端的输出上限，未生成完整答案。可调低思考强度后新建任务。",
    "limit": "生成量已达到上限，无法确认回答完整，未采纳判断，请复核。",
    "incomplete": "回答未完成，未采纳判断，请复核。",
    "invalid": "未返回完整有效的 JSON 结构化结果，未采纳判断，请复核。",
    "shape": "返回的判断字段与任务不匹配，请检查模型的 JSON 结构化输出支持。",
    "size": "返回内容过大，已停止读取。",
    "secret": "已拦截密钥回显，请检查模型与服务地址。",
    "probe_text": "文字校验码不匹配，未通过文字输入测试。",
    "probe_image": "合成图片的色块顺序不匹配，未通过图片识别测试。",
}


def _error_text(code, status=None):
    http = f"（HTTP {status}）" if type(status) is int and 300 <= status <= 599 else ""
    return "模型 API" + http + " " + _HINTS[code]


class ModelApiError(Exception):
    """Do not feed a provider response or an exception string to a job log."""

    def __init__(self, code, status=None):
        if code not in _HINTS:
            code = "request"
        if type(status) is not int or not 300 <= status <= 599:
            status = None
        super().__init__(_error_text(code, status))
        self.code = code
        self.status = status


class CapabilityError(ModelApiError, RuntimeError):
    """Editors can preserve the original material when observation failed."""


class DecisionError(ModelApiError, ValueError):
    """Preserve the editors' existing handling of invalid decision shapes."""


def _profile_id(profile):
    # Partition reused work directories without writing an endpoint into the log.
    stable = [profile.get(name) for name in ("protocol", "endpoint", "model", "reasoningEffort")]
    return hashlib.sha256(json.dumps(stable, ensure_ascii=True).encode("ascii")).hexdigest()[:32]


def start_entry(profile):
    return dict(provider="model_api", profileId=_profile_id(profile),
                protocol=profile.get("protocol") if profile.get("protocol") in ("responses", "anthropic") else "",
                reasoningEffort=model_api.reasoning_effort(profile, "off"), attempts=0)


def record(work, entry, error=None):
    if error is not None:
        truncated = error.code in ("length", "reasoning_limit")
        entry.update(finish="length" if truncated else error.code if error.code in ("refusal", "incomplete") else "error",
                     valid=False, truncated=truncated, reusable=False,
                     errorCode=error.code, httpStatus=error.status, error=str(error))
    try:
        with (Path(work) / LOG_NAME).open("a", encoding="utf8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError):
        # A locked log is never a reason to repeat a paid generation.
        pass


def _actual_effort(entry):
    # Older fixed-effort receipts may only have the pinned setting. Auto is
    # a local policy, never evidence of an effort sent to the provider.
    value = entry.get("reasoning_effort", entry.get("reasoningEffort"))
    if value in _SENT_EFFORTS:
        return value
    if value == "off" or value is None and "reasoning_effort" in entry:
        return "off"
    return "unknown"


def request_label(schema):
    """Only known editor actions can contribute text to the live progress log."""
    return _ACTIONS.get(schema, "模型判断") if isinstance(schema, str) else "模型判断"


def _public_model(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[\w./:@+ ()\-]{1,256}", name)
            or re.search(r"(?i)://|\bsk-|\bbearer\b|api[_ ]?key", name)):
        return "（已隐藏 ID）"
    return name if len(name) <= 48 else name[:45] + "…"


def summary(model, effort, successes, confirmed, distribution=None):
    parts = ["请求模型 " + _public_model(model)]
    if effort == "off":
        parts.append("未发送思考档位，使用服务端默认设置")
    else:
        if effort == "auto":
            labels = {"unknown": "未记录", "off": "未传"}
            counts = "、".join(f"{labels.get(key, key)}×{distribution[key]}"
                              for key in (*_SENT_EFFORTS, "off", "unknown") if distribution and distribution.get(key))
            parts.append("自动选档" + (" " + counts if counts else ""))
        elif effort in _SENT_EFFORTS:
            parts.append("请求档位 " + effort)
        if successes:
            parts.append("服务端已确认档位" if confirmed == successes else
                         "服务端未确认档位" if not confirmed else f"服务端确认档位 {confirmed}/{successes} 次")
    return " · ".join(parts)


class _Usage:
    """A duration and four independent coverage counts per logical API decision."""

    def __init__(self):
        self.requests = 0
        self.totals = Counter()
        self.coverage = Counter()

    def _add(self, field, value):
        self.totals[field] += value
        self.coverage[field] += 1

    def add(self, entry):
        self.requests += 1
        seconds = entry.get("seconds")
        if type(seconds) in (int, float) and 0 <= seconds <= 86400:
            self._add("ms", round(seconds * 1000))
        usage = entry.get("usage")
        if not isinstance(usage, dict):
            return
        for field, subset in (("input_tokens", "cached_tokens"), ("output_tokens", "reasoning_tokens")):
            total, included = usage.get(field), usage.get(subset)
            if type(total) is int and 0 <= total <= 2**31:
                self._add(field, total)
                if type(included) is int and 0 <= included <= total:
                    self._add(subset, included)

    def _amount(self, label, field):
        observed = self.coverage[field]
        if not observed:
            return label + ("未记录" if field == "ms" else "未返回")
        total = self.totals[field]
        text = f"{total / 1000:.3f}".rstrip("0").rstrip(".") + " 秒" if field == "ms" else str(total)
        if field in ("input_tokens", "output_tokens"):
            text += " token"
        if observed < self.requests:
            text += f"〔仅{observed}/{self.requests}次〕"
        return label + " " + text

    def detail(self, *, episode=False):
        if not self.requests:
            return ""
        duration = ("累计耗时" if episode and self.coverage["ms"] == self.requests else "耗时")
        parts = [self._amount(duration, "ms")]
        if not self.coverage["input_tokens"] and not self.coverage["output_tokens"]:
            parts.append("用量未返回")
        else:
            for name, field, label, subset in (("输入", "input_tokens", "缓存命中", "cached_tokens"),
                                               ("输出", "output_tokens", "思考", "reasoning_tokens")):
                item = self._amount(name, field)
                if self.coverage[field]:
                    item += "（" + ("含" if self.coverage[subset] else "") + self._amount(label, subset) + "）"
                parts.append(item)
        return " · ".join(parts)


def request_detail(entry):
    """Render one progress line without passing through model text, IDs, headers or error strings."""
    if not isinstance(entry, dict):
        return ""
    parts = [request_label(entry.get("schema"))]
    attempts = entry.get("attempts", 1)
    if type(attempts) is int and attempts > 0:
        actual = _actual_effort(entry)
        if actual in _SENT_EFFORTS:
            parts.append("请求档位 " + actual)
        else:
            parts.append("未发送思考档位" if actual == "off" else "实际档位未记录")
        usage = _Usage()
        usage.add(entry)
        parts.append(usage.detail())
    else:
        parts.append("未发送模型请求")
    code = entry.get("errorCode")
    if isinstance(code, str) and code in _HINTS:
        parts.append(_error_text(code, entry.get("httpStatus")))
    elif code or entry.get("valid") is False or entry.get("finish") not in ("stop", None):
        parts.append("本次判断未完成")
    elif entry.get("suspect_fields"):
        parts.append("说明达到字数上限，需复核")
    return " · ".join(parts)


def episode_detail(work, profile):
    """Read only the given episode. Never display untrusted error or response text."""
    if not model_api.is_api(profile):
        return ""
    missing = "外接模型 · 本集暂无可核实的 API 请求记录"
    successes = confirmed = failed = plain = suspect = 0
    usage, efforts = _Usage(), Counter()
    last_issue = model = ""
    try:
        effort = model_api.reasoning_effort(profile, "off")
        identity = _profile_id(profile)
        path = Path(work) / LOG_NAME
        if path.is_symlink() or not path.is_file():
            return missing
        with path.open("rb") as stream:
            for raw in stream:
                if len(raw) > 16384:
                    continue
                try:
                    row = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if (not isinstance(row, dict) or row.get("provider") != "model_api"
                        or row.get("profileId") != identity or row.get("protocol") != profile.get("protocol")
                        or row.get("reasoningEffort") != effort):
                    continue
                # Only an authenticated request writes the requested public model ID.
                name = row.get("model")
                verified = isinstance(name, str) and name == profile.get("model")
                if name is not None and not verified:
                    continue
                if verified:
                    model = name
                sent = type(row.get("attempts")) is int and row["attempts"] > 0
                actual = _actual_effort(row)
                if (row.get("finish") == "stop" and not row.get("errorCode")
                        and row.get("valid") is True and verified and sent):
                    successes += 1
                    confirmed += row.get("effortConfirmed") is True and actual in _SENT_EFFORTS
                    plain += row.get("structured") is False
                    suspect += bool(row.get("suspect_fields"))
                elif isinstance(row.get("errorCode"), str) and row["errorCode"] in _HINTS:
                    failed += 1
                    last_issue = _error_text(row["errorCode"], row.get("httpStatus")).removeprefix("模型 API").strip()
                else:
                    continue
                if sent and verified:
                    usage.add(row)
                    efforts[actual] += 1
    except (OSError, ValueError, TypeError, RecursionError):
        return missing
    if not successes and not failed:
        return missing
    parts = [summary(model, effort, successes, confirmed, efforts)] if model else []
    if successes:
        parts.append(f"成功 {successes} 次")
    if plain:
        parts.append(f"兼容 JSON {plain} 次")
    if suspect:
        parts.append(f"字数达上限 {suspect} 次需复核")
    if failed:
        parts.append(f"失败 {failed} 次，{last_issue}")
    if usage.requests:
        parts.append(usage.detail(episode=True))
    return " · ".join(parts)
