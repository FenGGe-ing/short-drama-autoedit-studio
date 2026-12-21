"""Translate authorized editor text and still images to non-streaming model APIs."""
import base64
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from http.client import HTTPException
import math
import re
import secrets
import struct
import time
import urllib.error
import urllib.request
from urllib.parse import quote, urlsplit
import zlib

if __package__:
    from . import model_api, model_api_log as audit
    from .model_api_log import CapabilityError, DecisionError, ModelApiError, episode_detail
else:
    import model_api
    import model_api_log as audit
    from model_api_log import CapabilityError, DecisionError, ModelApiError, episode_detail


# Workers normally run one API profile and one kind of decision at a time. Remember
# only the last verified fallback, without retaining a prompt, schema, or credential.
_last_plain_success = (None, 0.)
_last_claude_maximum = (None, None, 0.)
_progress = ContextVar("api_progress", default=None)


@contextmanager
def request_progress(publish):
    """Bind progress to this episode only. No credentials or prompts enter the callback."""
    count = 0

    def update(entry, finished):
        nonlocal count
        if finished:
            text = audit.request_detail(entry)
        else:
            count += 1
            action = audit.request_label(entry.get("schema"))
            effort = entry.get("reasoning_effort") or "服务默认"
            text = f"正在请求{action} · {effort}"
        publish(f"API 第{count}次 · {text}", finished)

    token = _progress.set(update)
    try:
        yield
    finally:
        _progress.reset(token)


def _notify(entry, *, finished):
    update = _progress.get()
    if update is not None and entry["attempts"]:
        try:
            update(entry, finished)
        except (OSError, ValueError, TypeError, RuntimeError):
            # A transient failure to refresh status cannot invalidate a paid answer.
            pass


# The automatic policy is scoped to the official Flash Responses model.
# Visual facts and exact lookups don't need a second, narrative analysis.
_DIRECT = frozenset({"camera_decision", "camera_detail", "heard_variants",
                     "music_locations", "connection_test"})
_NARRATIVE = frozenset({"story_focus", "story_contrast", "music_narrative"})


def request_effort(profile, schema):
    """Resolve a pinned preference without modifying the job or its credential binding."""
    selected = model_api.reasoning_effort(profile, "off")
    if not model_api.flash_responses(profile):
        if selected in ("auto", "none"):
            raise ModelApiError("effort")
        return selected
    if selected == "auto":
        if schema in _DIRECT:
            return "none"
        return "high" if schema in _NARRATIVE else "low"
    # Use the canonical wire value for legacy aliases on this endpoint.
    return "high" if selected in ("medium", "xhigh") else selected


def cache_identity(profile):
    """Pair with the task's authorized scope and exact payload. Never include a key."""
    effort = model_api.reasoning_effort(profile, "off")
    return ["model-api-v3", profile["protocol"], profile["endpoint"], profile["model"],
            "flash-auto-v1" if effort == "auto" else effort]


def _credential(profile):
    try:
        return model_api.credential(profile)
    except model_api.ConfigError as error:
        raise ModelApiError(error.code) from None
    except ValueError:
        raise ModelApiError("credential") from None


def validate_cached_access(work, profile):
    """Only already-approved plans may outlive revocation, not new cached judgments."""
    if model_api.is_api(profile):
        try:
            _credential(profile)
        except ModelApiError as error:
            audit.record(work, audit.start_entry(profile), error)
            raise


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _schema(node, anthropic):
    """Keep structural constraints. Move unsupported bounds to descriptions."""
    out, hints = {}, []
    for key, value in node.items():
        if key == "properties":
            out[key] = {name: _schema(field, anthropic) for name, field in value.items()}
        elif key == "items":
            out[key] = _schema(value, anthropic)
        elif key in ("minLength", "maxLength") or (anthropic and (
                key in ("minimum", "maximum", "maxItems") or key == "minItems" and value > 1)):
            hints.append(f"{key}={value}")
        elif key == "enum":
            out[key] = list(dict.fromkeys(value))
        else:
            out[key] = value
    if hints:
        out["description"] = " ".join(filter(None, [out.get("description"), *hints]))
    return out


def _parts(content, anthropic):
    if isinstance(content, str):
        content = [dict(type="text", text=content)]
    if not isinstance(content, list) or not content:
        raise ModelApiError("input")
    blocks = []
    for part in content:
        if not isinstance(part, dict):
            raise ModelApiError("input")
        if part.get("type") == "text":
            text = part.get("text")
            if not isinstance(text, str) or re.search(r"data:[^,\s]{0,120};base64,", text, re.I):
                raise ModelApiError("input")
            blocks.append(dict(type="text" if anthropic else "input_text", text=text))
        elif part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
            uri = part["image_url"].get("url")
            match = isinstance(uri, str) and re.fullmatch(r"data:(image/(?:jpeg|png));base64,([A-Za-z0-9+/=]+)", uri)
            if not match:
                raise ModelApiError("input")
            try:
                raw = base64.b64decode(match[2], validate=True)
            except ValueError:
                raise ModelApiError("input") from None
            if match[1] == "image/jpeg":
                valid = raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9")
            else:
                valid = (raw.startswith(b"\x89PNG\r\n\x1a\n") and raw.endswith(b"IEND\xaeB\x60\x82")
                         and b"IDAT" in raw and b"acTL" not in raw[:raw.find(b"IDAT")])
            if not valid:
                raise ModelApiError("input")
            if anthropic:
                blocks.append(dict(type="image", source=dict(type="base64", media_type=match[1], data=match[2])))
            else:
                blocks.append(dict(type="input_image", image_url=uri, detail="auto"))
        else:
            raise ModelApiError("input")
    return blocks


def build_body(profile, payload, *, structured=True):
    if (profile.get("protocol") not in model_api.PROTOCOLS
            or not isinstance(payload.get("messages"), list) or not payload["messages"]
            or any(not isinstance(row, dict) or row.get("role") != "user" for row in payload["messages"])):
        raise ModelApiError("input")
    anthropic = profile["protocol"] == "anthropic"
    spec = payload["response_format"]["json_schema"]
    effort = request_effort(profile, spec["name"])
    messages = [dict(role=row["role"], content=_parts(row.get("content"), anthropic))
                for row in payload["messages"]]
    # No local token settings travel to the provider. The official Claude
    # Messages endpoint requires a model-specific maximum at dispatch time.
    body = dict(model=profile["model"], stream=False)
    if anthropic:
        body.update(messages=messages)
        if effort != "off":
            body["output_config"] = dict(effort=effort)
    else:
        body.update(input=messages, store=False)
        if effort != "off":
            body["reasoning"] = dict(effort=effort)
    if structured:
        fmt = dict(type="json_schema", schema=_schema(spec["schema"], anthropic))
        if anthropic:
            body.setdefault("output_config", {})["format"] = fmt
        else:
            body["text"] = dict(format=dict(fmt, name=spec["name"], strict=True))
    else:
        # Some protocol-compatible providers reject the optional structured-output fields.
        instruction = "只返回符合以下 JSON Schema 的 JSON 对象，无需代码围栏或解释。\n"
        messages[-1]["content"].append(dict(type="text" if anthropic else "input_text",
                                             text=instruction + json.dumps(spec["schema"], ensure_ascii=False)))
    return body


def _matches(value, schema):
    """Check the decision shapes before caching, including on schema-less gateways."""
    kind = schema["type"]
    if kind == "object":
        fields = schema["properties"]
        return (isinstance(value, dict) and set(value) == set(fields)
                and all(_matches(value[name], spec) for name, spec in fields.items()))
    if kind == "array":
        return (isinstance(value, list) and schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value))
                and all(_matches(item, schema["items"]) for item in value))
    if "enum" in schema and value not in schema["enum"]:
        return False
    if kind == "string":
        return (isinstance(value, str)
                and schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value))
                and not re.search(r"[\ud800-\udfff]", value))
    if kind in ("number", "integer"):
        return ((type(value) is int or (kind == "number" and type(value) is float))
                and schema.get("minimum", value) <= value <= schema.get("maximum", value))
    return kind == "boolean" and type(value) is bool


def _unique_fields(pairs):
    # Never keep raw text with a shadowed value that escaped schema or secret checks.
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("模型判断包含重复字段。")
    return fields


def _finite_number(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("模型判断包含非有限数值。")
    return value


def _strict_json(content):
    return json.loads(content, object_pairs_hook=_unique_fields,
                      parse_constant=_finite_number, parse_float=_finite_number)


def valid_cached_result(result, payload):
    """Accept existing local and API decisions only if complete and usable by this task."""
    if (not isinstance(result, dict) or result.get("error") or result.get("refusal")
            or result.get("truncated") or result.get("incomplete_details")
            or result.get("status") not in ("completed", "ok", None)):
        return False
    choices = result.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return False
    choice = choices[0]
    message = choice.get("message")
    if (choice.get("finish_reason") != "stop" or choice.get("incomplete_details")
            or choice.get("truncated") or choice.get("refusal") or not isinstance(message, dict)
            or message.get("role") not in ("assistant", None) or message.get("refusal")
            or not isinstance(message.get("content"), str)):
        return False
    try:
        decision = _strict_json(message["content"])
        spec = (payload.get("response_format") or {}).get("json_schema")
        return _matches(decision, spec["schema"]) if spec is not None else isinstance(decision, dict)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return False


def _echoes_key(value, key):
    if isinstance(value, dict):
        return any(_echoes_key(part, key) for part in value.values()) or (
            len(key) >= 8 and any(key in field for field in value))
    if isinstance(value, list):
        return any(_echoes_key(part, key) for part in value)
    return isinstance(value, str) and (value == key or len(key) >= 8 and key in value)


def _text_blocks(content, expected):
    if not isinstance(content, list):
        raise CapabilityError("invalid")
    parts = []
    for block in content:
        _check_completed(block)
        if block.get("type") == expected:
            if not isinstance(block.get("text"), str):
                raise CapabilityError("invalid")
            parts.append(block["text"])
    return parts


def _usage(result):
    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        return {}
    counts = {k: usage[k] for k in ("input_tokens", "output_tokens", "total_tokens")
              if type(usage.get(k)) is int and 0 <= usage[k] <= 2**31}
    for total, subset in (("input_tokens", "cached_tokens"), ("output_tokens", "reasoning_tokens")):
        details = usage.get(total + "_details")
        value = details.get(subset) if isinstance(details, dict) else None
        if type(value) is int and 0 <= value <= counts.get(total, -1):
            counts[subset] = value
    return counts


def _check_completed(item):
    if not isinstance(item, dict):
        raise CapabilityError("invalid")
    details = item.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else item.get("stop_reason") or item.get("finish_reason")
    if (item.get("type") == "refusal" or item.get("refusal") or item.get("status") == "refused"
            or reason in ("refusal", "content_filter", "safety")):
        raise CapabilityError("refusal")
    if reason in ("model_context_window_exceeded", "context_length_exceeded", "context_window_exceeded"):
        raise CapabilityError("context")
    if (reason in ("max_tokens", "max_output_tokens", "length")
            or item.get("stop_type") == "limit" or item.get("truncated")):
        raise CapabilityError("length")
    if (details is not None or item.get("status") not in ("completed", None)
            or item.get("finish_reason") not in ("stop", "end_turn", None)
            or item.get("role") not in ("assistant", None) or item.get("error")):
        raise CapabilityError("incomplete")


def _extract(result, anthropic):
    if not isinstance(result, dict):
        raise CapabilityError("invalid")
    if result.get("error") or result.get("type") == "error":
        raise _rejection(result, None)
    _check_completed(result)
    if anthropic:
        if result.get("stop_reason") not in ("end_turn", "stop_sequence", None):
            raise CapabilityError("incomplete")
        parts = _text_blocks(result.get("content"), "text")
    else:
        # Some gateways also supply output_text. It must never override a refusal or a partial item.
        parts = []
        items = result.get("output")
        if items is not None and not isinstance(items, list):
            raise CapabilityError("invalid")
        for item in items or []:
            _check_completed(item)
            if item.get("type") == "message":
                parts.extend(_text_blocks(item.get("content"), "output_text"))
        if not parts and isinstance(result.get("output_text"), str):
            parts = [result["output_text"]]
    text = "".join(parts).strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^json\b", "", text[3:-3].strip(), flags=re.IGNORECASE).strip()
    if not text:
        raise CapabilityError("invalid")
    return dict(choices=[dict(finish_reason="stop", message=dict(role="assistant", content=text))],
                usage=_usage(result))


def _diagnostics(error):
    """Classify only diagnostic fields. A gateway may echo the whole request alongside them."""
    if isinstance(error, bytes):
        try:
            error = _strict_json(error)
        except (ValueError, RecursionError):
            if error.lstrip().startswith((b"{", b"[")):
                return ""  # Never search a truncated JSON echo for retry signals.
            error = error.decode("utf8", "replace")
    if isinstance(error, dict):
        error = error.get("error") or error.get("detail") or error
    hints = []
    for part in error if isinstance(error, list) else [error]:
        if isinstance(part, dict):
            hints.extend(part[k] for k in ("param", "code", "type", "message", "msg", "detail")
                         if isinstance(part.get(k), str))
            if isinstance(part.get("loc"), list):
                hints.append(".".join(x for x in part["loc"] if isinstance(x, str)))
        elif isinstance(part, str):
            hints.append(part)
    return " ".join(hints).lower()


def _rejection(raw, status, effort="off"):
    if status in (401, 403):
        return ModelApiError("auth", status)
    if status in (402, 429):
        return ModelApiError("quota", status)
    if status == 413:
        return CapabilityError("input_size", status)
    if status is not None and 300 <= status < 400:
        return ModelApiError("redirect", status)
    if status is not None and status >= 500:
        return ModelApiError("service", status)
    detail = _diagnostics(raw)
    if re.search(r"authentication_error|invalid_api_key|permission_error|未授权|密钥无效", detail):
        return ModelApiError("auth", status)
    if re.search(r"insufficient_quota|rate_limit|额度不足|余额不足", detail):
        return ModelApiError("quota", status)
    if re.search(r"refusal|refused|content[_ ]filter|safety|拒答|内容过滤", detail):
        return CapabilityError("refusal", status)
    if re.search(r"model[_ ]not[_ ]found|invalid[_ ]model\b|unknown model\b|model (?:does not exist|not exist)|模型不存在|无效的模型", detail):
        return ModelApiError("model_id", status)
    if re.search(r"context[_ ](?:length|window)[_ ]exceeded|maximum context length|prompt is too long|上下文.{0,6}超", detail):
        return CapabilityError("context", status)
    if ("max_tokens" in detail or "max_output_tokens" in detail) and re.search(r"required|missing|必填|缺少", detail):
        return ModelApiError("tokens_required", status)
    if re.search(r"effort|reasoning|thinking|思考|推理档位", detail):
        return ModelApiError("effort", status)
    if re.search(r"image|vision|multimodal|图片|图像|多模态", detail):
        return CapabilityError("image", status)
    if re.search(r"output_config\.format|text\.format|json[_ ]schema|structured[_ ]output|response_format|结构化", detail):
        return CapabilityError("format", status)
    if "output_config" in detail:
        # On Messages, output_config can carry BOTH effort and format.
        if effort != "off":
            return ModelApiError("output_config", status)
        return CapabilityError("format", status)
    return ModelApiError("request", status)


def _exchange(profile, url, key, timeout, *, body=None):
    host = urlsplit(url).hostname
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if profile["protocol"] == "anthropic":
        # Gateways commonly implement the original Messages wire version.
        version = "2026-10-21" if host == "api.anthropic.com" else "2023-06-01"
        headers.update({"x-api-key": key, "anthropic-version": version})
    else:
        headers["Authorization"] = "Bearer " + key
    handlers = [_NoRedirect()]
    if host in model_api.LOCAL_HOSTS:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    try:
        data = None if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf8")
        req = urllib.request.Request(url, data=data, headers=headers, method="GET" if body is None else "POST")
        with opener.open(req, timeout=timeout) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise CapabilityError("size")
        return _strict_json(raw)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = b""
            if exc.code in (400, 422):
                try:
                    detail = exc.read(16384)
                except (OSError, HTTPException):
                    pass
            raise _rejection(detail, exc.code, model_api.reasoning_effort(profile, "off")) from None
    except (OSError, HTTPException):
        raise ModelApiError("network") from None
    except (ValueError, TypeError, RecursionError):
        raise CapabilityError("invalid") from None


def _post(profile, body, key, timeout):
    return _exchange(profile, profile["endpoint"], key, timeout, body=body)


def _requires_model_maximum(profile):
    # No model discovery on custom endpoints. In particular, DeepSeek's
    # Messages HTTP interface accepts omission like its Responses API.
    return (profile["protocol"] == "anthropic"
            and re.fullmatch(r"(?i:https://api\.anthropic\.com)(?::443)?/v1/messages",
                             profile["endpoint"]) is not None)


def _claude_maximum(profile, key, *, testing):
    """Return the model maximum and whether a network lookup took place."""
    global _last_claude_maximum
    model = profile["model"]
    if model in (".", "..") or not _requires_model_maximum(profile):
        raise ModelApiError("model_id")
    cached_model, maximum, expires = _last_claude_maximum
    if not testing and model == cached_model and time.monotonic() < expires:
        return maximum, False
    url = profile["endpoint"].removesuffix("/messages") + "/models/" + quote(model, safe="")
    result = _exchange(profile, url, key, 15)
    maximum = result.get("max_tokens") if isinstance(result, dict) and not result.get("error") else None
    if type(maximum) is not int or maximum <= 0:
        raise ModelApiError("model_maximum")
    if not testing:
        _last_claude_maximum = (model, maximum, time.monotonic() + 3600)
    return maximum, True


def _send(profile, payload, entry, *, probe_key=None):
    global _last_plain_success
    testing = probe_key is not None
    anthropic = profile["protocol"] == "anthropic"
    spec = payload["response_format"]["json_schema"]
    identity = (*cache_identity(profile), hashlib.sha256(
        json.dumps(spec, ensure_ascii=False, separators=(",", ":")).encode("utf8")).digest())
    last_identity, expires = _last_plain_success
    use_plain = not testing and last_identity == identity and time.monotonic() < expires
    for structured in ((False,) if use_plain else (True, False)):
        # Re-read the job's authorization even on the optional same-service JSON retry.
        key = probe_key if testing else _credential(profile)
        body = build_body(profile, payload, structured=structured)
        if len(key) >= 8 and _echoes_key(body, key):
            raise ModelApiError("secret")
        if _requires_model_maximum(profile):
            body["max_tokens"], looked_up = _claude_maximum(profile, key, testing=testing)
            # Access may have been revoked during the model lookup.
            if looked_up and not testing:
                key = _credential(profile)
                if len(key) >= 8 and _echoes_key(body, key):
                    raise ModelApiError("secret")
            entry["max_tokens"] = body["max_tokens"]
        name = spec["name"]
        entry.update(schema=name if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) else "decision",
                     model=profile["model"], structured=structured,
                     tokenPolicy="model_maximum" if "max_tokens" in body else "service_default",
                     reasoning_effort=body.get("output_config" if anthropic else "reasoning", {}).get("effort"),
                     images=sum(block["type"] in ("image", "input_image")
                                for message in body["messages" if anthropic else "input"]
                                for block in message["content"]), audioSent=False)
        entry["attempts"] += 1
        if not testing and entry["attempts"] == 1:
            _notify(entry, finished=False)
        try:
            result = _post(profile, body, key, 60 if testing else 180)
        except ModelApiError as error:
            if not testing and structured and error.status in (400, 422) and error.code == "format":
                # Retry only an explicit rejection of a schema field, never a completed generation.
                entry["formatRejected"] = error.status
                continue
            raise
        entry["usage"] = _usage(result)
        try:
            answer = _extract(result, anthropic)
        except CapabilityError as error:
            usage = entry["usage"]
            entry["at_token_limit"] = error.code == "length"
            if (error.code == "length" and usage.get("output_tokens", 0) > 0
                    and usage.get("reasoning_tokens") == usage["output_tokens"]):
                raise CapabilityError("reasoning_limit", error.status) from None
            raise
        # Only a protocol field in the response can confirm an effort. Output
        # text, reasoning token counts and a 200 status cannot prove it.
        config = result.get("output_config" if anthropic else "reasoning")
        reported = config.get("effort") if isinstance(config, dict) else None
        effort = entry["reasoning_effort"]
        if effort is not None and reported is not None and reported != effort:
            raise ModelApiError("effort_mismatch")
        entry.update(effortConfirmed=effort is not None and reported == effort,
                     modelConfirmed=result.get("model") == profile["model"])
        try:
            decision = _strict_json(answer["choices"][0]["message"]["content"])
        except (ValueError, TypeError, RecursionError):
            raise CapabilityError("invalid") from None
        if not _matches(decision, spec["schema"]):
            raise DecisionError("shape")
        if _echoes_key(decision, key):
            raise ModelApiError("secret")
        if not testing:
            # Retain schema and completeness checks without a local token allowance.
            if __package__:
                from . import model_answer
            else:
                import model_answer
            entry.update(model_answer.assess(answer, {"response_format": payload["response_format"]}))
        if not structured and not use_plain:
            _last_plain_success = (identity, time.monotonic() + 300)
        return answer


def request(profile, payload, work):
    started = time.perf_counter()
    entry = audit.start_entry(profile)
    try:
        answer = _send(profile, payload, entry)
    except ModelApiError as error:
        entry["seconds"] = round(time.perf_counter() - started, 3)
        audit.record(work, entry, error)
        _notify(entry, finished=True)
        raise
    entry["seconds"] = round(time.perf_counter() - started, 3)
    audit.record(work, entry)
    _notify(entry, finished=True)
    return answer


def _probe_payload():
    """A synthetic PNG and fresh text nonce. Only the pixels reveal the color order."""
    # The small desktop Python does not ship Pillow.
    colors = dict(red=b"\xff\0\0", green=b"\0\xff\0", blue=b"\0\0\xff", yellow=b"\xff\xff\0",
                  white=b"\xff\xff\xff", black=b"\0\0\0")
    expected = dict(code=str(10000 + secrets.randbelow(90000)),
                    colors=secrets.SystemRandom().sample(list(colors), 3))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    row = b"\x00" + b"".join(colors[name] * 96 for name in expected["colors"])
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 288, 96, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(row * 96)) + chunk(b"IEND", b""))
    prompt = ("请返回 JSON。将文字校验码 " + expected["code"] + " 原样写入字符串 code。"
              "将图片中三个等宽色块从左到右的颜色写入数组 colors，使用小写英文名称。")
    content = [dict(type="text", text=prompt),
               dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(png).decode()))]
    schema = dict(type="object", additionalProperties=False, required=["code", "colors"],
                  properties=dict(code=dict(type="string"),
                                  colors=dict(type="array", minItems=3, maxItems=3,
                                              items=dict(type="string", enum=list(colors)))))
    payload = dict(messages=[dict(role="user", content=content)],
                   response_format=dict(type="json_schema", json_schema=dict(name="connection_test", schema=schema)))
    return payload, expected


def probe(profile, key):
    """One synthetic generation, with no job, logging, retries or capability cache writes."""
    payload, expected = _probe_payload()
    entry = audit.start_entry(profile)
    answer = _send(profile, payload, entry, probe_key=key)
    actual = _strict_json(answer["choices"][0]["message"]["content"])
    if actual["code"] != expected["code"]:
        raise ModelApiError("probe_text")
    if actual["colors"] != expected["colors"]:
        raise ModelApiError("probe_image")
    return "文字、图片和结构化输出测试通过 · " + audit.summary(
        profile["model"], entry["reasoning_effort"] or "off", 1, int(entry["effortConfirmed"]))
