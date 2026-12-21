"""Per-installation model choice. Only a public, pinned profile enters a task."""
import base64
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


APP = Path(__file__).resolve().parents[1]
PROTOCOLS = {"responses": ("https://api.openai.com/v1", "Responses"),
             "anthropic": ("https://api.anthropic.com/v1", "Anthropic Messages")}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
REASONING_EFFORTS = ("off", "low", "medium", "high", "xhigh", "max", "auto", "none")
DEFAULT_EFFORT = "high"
DEEPSEEK_ID_HINT = "DeepSeek 官方接口的 V4.1 Flash 模型 ID 请填 deepseek-flash。保存后请新建剪辑，旧任务仍绑定原 ID。"


class ConfigError(ValueError):
    """A static, public validation hint. Never include submitted values."""

    def __init__(self, message, *, code="credential"):
        super().__init__(message)
        self.code = code


def reasoning_effort(data, default=DEFAULT_EFFORT):
    value = data.get("reasoningEffort", default)
    if value not in REASONING_EFFORTS:
        raise ConfigError("请选择有效的模型思考档位。")
    return value


def _path(root):
    return Path(root) / "数据" / "模型API.json"


def _read(root):
    try:
        data = json.loads(_path(root).read_bytes())
        if (not isinstance(data, dict) or type(data.get("enabled")) is not bool or
                any(not isinstance(data.get(field, ""), str)
                    for field in ("model", "baseUrl", "protocol", "protected"))):
            raise ValueError
        return data
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        raise ConfigError("无法读取模型 API 设置。请在「环境与高级」重新保存或清除密钥。") from None


def status(root):
    """Never expose even an encrypted credential to the WebView."""
    invalid = False
    try:
        data = _read(root)
    except ValueError:
        data = {}
        invalid = True
    protocol = data.get("protocol")
    if not isinstance(protocol, str) or protocol not in PROTOCOLS:
        protocol = "responses"
    profile = None
    if data:
        try:
            selected = _new_task_profile(data)
            _decode(data, selected)
            profile = selected
        except ValueError:
            invalid = True
    # Corrupted or manually edited settings may put credentials into public fields.
    return dict(enabled=data.get("enabled") is True, protocol=protocol,
                baseUrl=data["baseUrl"] if profile else PROTOCOLS[protocol][0],
                reasoningEffort=profile["reasoningEffort"] if profile else DEFAULT_EFFORT,
                model=data["model"] if profile else "", hasKey=bool(profile), invalid=invalid)


def endpoint(protocol, base_url):
    if not isinstance(protocol, str) or protocol not in PROTOCOLS:
        raise ConfigError("请选择 OpenAI Responses 或 Anthropic Messages。")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ConfigError("请填写模型 API 服务地址。")
    url = base_url.strip().rstrip("/")
    try:
        parsed = urlsplit(url)
        good = (parsed.hostname and parsed.port != 0 and parsed.username is None
                and parsed.scheme in ("http", "https") and url.isascii()
                and "%" not in parsed.netloc
                and not re.search(r'[\s\\?#\x00-\x1f\x7f]', unquote(url)))
    except ValueError:
        good = False
    if not good:
        raise ConfigError("模型 API 地址无效。请填写不含账号、密钥或查询参数的服务地址。")
    if parsed.scheme == "http" and not re.fullmatch(
            r"(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?", parsed.netloc, re.IGNORECASE):
        raise ConfigError("请使用 HTTPS 服务地址。本机回环地址也可使用 HTTP。")
    method = "/responses" if protocol == "responses" else "/messages"
    if parsed.path.endswith(method):
        return url
    if parsed.path.endswith(("/responses", "/messages", "/chat/completions")):
        raise ConfigError("API 地址与所选协议不匹配，请检查服务地址和协议。")
    return url + ("/v1" if not parsed.path else "") + method


def _profile(data):
    protocol = data.get("protocol")
    url = endpoint(protocol, data.get("baseUrl"))
    model = data.get("model")
    if not isinstance(model, str) or not model.strip() or not model.isprintable() or len(model) > 256:
        raise ConfigError("请填写服务商提供的模型 ID。")
    if re.search(r"(?i)(?:\bsk-[a-z0-9_-]{12,}|\bbearer\s+|(?:api[_-]?key|token)=)",
                 unquote(url) + "\n" + model):
        raise ConfigError("请仅在 API Key 栏填写密钥。")
    profile = dict(provider="model_api", protocol=protocol, endpoint=url, model=model.strip(),
                   label=f"{PROTOCOLS[protocol][1]} · {model.strip()}")
    flash = flash_responses(profile)
    effort = reasoning_effort(data, "auto" if flash else DEFAULT_EFFORT)
    if effort in ("auto", "none") and not flash:
        raise ConfigError("按任务分配和关闭思考仅适用于 DeepSeek 官方 Responses 的 deepseek-flash。")
    return dict(profile, reasoningEffort=effort)


def is_api(profile):
    return isinstance(profile, dict) and profile.get("provider") == "model_api"


def deepseek_responses(profile):
    """Only the official Responses route. Proxies have their own IDs and limits."""
    url = profile.get("endpoint")
    return (profile.get("protocol") == "responses" and isinstance(url, str)
            and re.fullmatch(r"(?i:https://api\.deepseek\.com)(?::443)?/(?:v1/)?responses", url) is not None)


def flash_responses(profile):
    return deepseek_responses(profile) and profile.get("model") == "deepseek-flash"


def _new_task_profile(data):
    """Read through an old all-Max preference without rewriting it or changing pinned jobs."""
    profile = _profile(data)
    if ("effortPolicyVersion" not in data and profile["reasoningEffort"] == "max"
            and flash_responses(profile)):
        return dict(profile, reasoningEffort="auto")
    return profile


def validate_target(profile):
    # Keep reading old profiles and their bound keys possible, including when
    # the user is correcting only the model ID. Never switch models silently.
    if (is_api(profile) and deepseek_responses(profile)
            and str(profile.get("model")).casefold() == "deepseek-v4.1-flash"):
        raise ConfigError(DEEPSEEK_ID_HINT, code="deepseek_id")


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _protect(value, profile, *, decrypt=False):
    """Windows DPAPI, current user only. Bind the key to the exact destination."""
    context = ("AutoEditStudio/v1\n" + profile["protocol"] + "\n" + profile["endpoint"]).encode()
    source = _Blob(len(value), ctypes.cast(ctypes.c_char_p(value), ctypes.c_void_p))
    entropy = _Blob(len(context), ctypes.cast(ctypes.c_char_p(context), ctypes.c_void_p))
    output = _Blob()
    try:
        dll = ctypes.WinDLL("crypt32")
        call = dll.CryptUnprotectData if decrypt else dll.CryptProtectData
        call.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob),
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
        call.restype = wintypes.BOOL
        # CRYPTPROTECT_UI_FORBIDDEN, no machine-level scope or prompts.
        if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 1, ctypes.byref(output)):
            raise OSError
        try:
            return ctypes.string_at(output.data, output.size)
        finally:
            ctypes.memset(output.data, 0, output.size)
            ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(output.data))
    except (AttributeError, OSError):
        raise ConfigError("当前 Windows 用户无法读取密钥，请重新填写 API Key。" if decrypt else
                          "无法使用 Windows 加密保存 API Key。请检查当前用户环境。") from None


def _validate_key(key, profile):
    if not re.fullmatch(r"[!-~]{1,8192}", key):
        raise ConfigError("API Key 不能包含空格、换行或非英文符号。")
    # A gateway may use a one-character placeholder, so don't search for it
    # inside arbitrary words. Reject a pasted key in any public address or ID.
    for field in (profile["model"], profile["endpoint"], unquote(profile["endpoint"])):
        if key == field or (len(key) >= 8 and key in field) or (len(key) >= 4 and key in field.split("/")):
            raise ConfigError("请仅在 API Key 栏填写密钥。")
    return key


def _decode(data, profile):
    try:
        blob = base64.b64decode(data.get("protected") or "", validate=True)
    except (ValueError, TypeError):
        blob = b""
    if not blob:
        raise ConfigError("请在「环境与高级」填写 API Key 并保存。")
    try:
        key = _protect(blob, profile, decrypt=True).decode("ascii")
    except UnicodeDecodeError:
        raise ConfigError("无法读取密钥，请重新填写 API Key。") from None
    return _validate_key(key, profile)


def _draft_key(payload):
    key = payload.get("apiKey", "")
    if not isinstance(key, str):
        raise ConfigError("请填写有效的 API Key。")
    return key.strip()


def _bound_secret(root, profile):
    old = _read(root)
    if not old.get("protected"):
        raise ConfigError("请先填写 API Key。")
    before = _profile(old)
    if (before["protocol"], before["endpoint"]) != (profile["protocol"], profile["endpoint"]):
        raise ConfigError("更换协议或服务地址后，请重新填写 API Key。")
    return old


def save(root, payload):
    if not isinstance(payload, dict) or type(payload.get("enabled")) is not bool:
        raise ConfigError("模型 API 设置无效。")
    path = _path(root)
    if payload.get("clearKey") is True:
        path.unlink(missing_ok=True)
        return
    enabled = payload["enabled"]
    key = _draft_key(payload)
    if not key and not enabled:
        data = _read(root)
        if not data:
            return
        data["enabled"] = False
    else:
        profile = _profile(payload)
        validate_target(profile)
        if key:
            _validate_key(key, profile)
            protected = base64.b64encode(_protect(key.encode("ascii"), profile)).decode("ascii")
        else:
            protected = _bound_secret(root, profile)["protected"]
        data = dict(enabled=enabled, protocol=profile["protocol"], model=profile["model"], effortPolicyVersion=1,
                    reasoningEffort=profile["reasoningEffort"],
                    baseUrl=payload["baseUrl"].strip().rstrip("/"), protected=protected)
        _decode(data, profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    if __package__:
        from .native.state import write
    else:
        from native.state import write
    write(path, data)


def active_profile(root):
    data = _read(root)
    if not data.get("enabled"):
        return None
    profile = _new_task_profile(data)
    validate_target(profile)
    _decode(data, profile)
    return profile


def credential(profile):
    # A resumed job cannot redirect a key by changing fields in job.json.
    data = _read(APP)
    if not data.get("enabled"):
        raise ConfigError("模型 API 已停用或密钥已清除，未发送请求。", code="revoked")
    validate_target(profile)
    # Old jobs retain their exact saved choice. The automatic default is only
    # available to new tasks while this installation still has the old setting.
    expected = _new_task_profile(data) if profile.get("reasoningEffort") == "auto" else _profile(data)
    # A pre-v0.4 task never sent an effort. Keep that wire contract on an
    # untouched installation or when the user has explicitly selected off.
    if (is_api(profile) and "reasoningEffort" not in profile
            and data.get("reasoningEffort", "off") == "off"):
        expected.pop("reasoningEffort")
    if expected != profile:
        raise ConfigError("任务的模型 API 与当前设置不一致，请恢复原协议、地址、模型和思考档位。旧任务请选择不传档位。",
                          code="profile_changed")
    return _decode(data, profile)


def checked_profile(profile):
    if not is_api(profile):
        raise ConfigError("模型 API 配置无效，请重新保存。")
    credential(profile)
    return profile


def test_connection(root, payload):
    """Explicit, non-persistent probe. An empty draft key may use only its bound destination."""
    if __package__:
        from . import model_transport
    else:
        import model_transport
    try:
        if (not isinstance(payload, dict) or payload.get("enabled", True) is not True
                or payload.get("clearKey")):
            raise ConfigError("请先启用模型 API 并填写要测试的设置。")
        profile = _profile(payload)
        validate_target(profile)
        key = _draft_key(payload)
        if key:
            key = _validate_key(key, profile)
        else:
            key = _decode(_bound_secret(root, profile), profile)
        return dict(ok=True, message=model_transport.probe(profile, key))
    except (ConfigError, model_transport.ModelApiError) as error:
        return dict(ok=False, error=str(error))
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return dict(ok=False, error="未完成模型 API 测试，请检查设置和网络。")
