"""Validate one structured answer, and keep prompts and private reasoning out of receipts."""
import hashlib
import json
import math
import re

if __package__:
    from . import model_transport
else:
    import model_transport


def incomplete_explanation(text, limit):
    """A natural sentence ending can be complete even at the field boundary."""
    return (isinstance(text, str) and len(text) >= limit
            and not text.rstrip().endswith(tuple('。！？.!?')))


def _field_limits(value, schema, counts, suspect, name=''):
    if isinstance(value, dict):
        for key, item in value.items():
            _field_limits(item, schema['properties'][key], counts, suspect, key)
    elif isinstance(value, list):
        for item in value:
            _field_limits(item, schema['items'], counts, suspect, name)
    elif (isinstance(value, str) and 'enum' not in schema and len(value) == schema.get('maxLength')
          and len(value) > schema.get('minLength', 0)):
        label = name if re.fullmatch('[a-zA-Z0-9_]{1,48}', name) else 'field'
        counts[label] = counts.get(label, 0) + 1
        # A fixed quote or ID can legitimately fill its field. A free-form explanation
        # at the boundary without a sentence ending deserves review, even with stop.
        if (name in {'note', 'reason', 'r', 'cause', 'evidence', 'c_link', 'e_because', 'explanation'}
                and incomplete_explanation(value, schema['maxLength'])):
            suspect.add(label)


def assess(result, payload):
    """Separate generation cutoff from a fully parsed answer at a schema limit."""
    data = result if isinstance(result, dict) else {}
    choices = data.get('choices')
    one = isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
    choice = choices[0] if one else {}
    message = choice.get('message') if isinstance(choice.get('message'), dict) else {}
    finish = choice.get('finish_reason')
    parts = (data, choice, message)
    cutoffs = ('limit', 'length', 'max_tokens', 'max_output_tokens')
    truncated = any(obj.get('truncated') or obj.get('stopped_limit') or obj.get('stop_type') in cutoffs
                    or obj.get('stop_reason') in cutoffs or obj.get('finish_reason') in cutoffs
                    or obj.get('status') == 'incomplete' or obj.get('incomplete_details') for obj in parts)
    valid = (one and not truncated and all(obj.get('status') in (None, 'completed', 'ok')
             and not obj.get('error') and not obj.get('refusal') for obj in parts)
             and model_transport.valid_cached_result(data, payload))
    limits, suspect = {}, set()
    spec = (payload.get('response_format') or {}).get('json_schema')
    if valid and spec:
        decision = json.loads(message['content'])
        _field_limits(decision, spec['schema'], limits, suspect)
    usage = data.get('usage')
    total = usage.get('completion_tokens') if isinstance(usage, dict) else None
    maximum = payload.get('max_tokens')
    full = type(total) is int and type(maximum) is int and total >= maximum
    return dict(finish=finish if finish in ('stop', *cutoffs) else 'other',
                valid=valid, truncated=truncated, at_token_limit=full, field_limits=limits,
                suspect_fields=sorted(suspect), reusable=valid and not full and not suspect)


def metrics(data, key):
    # A backend can add arbitrary fields. Do not write them (or any text) to disk.
    allowed = (('prompt_tokens', 'completion_tokens', 'input_tokens', 'output_tokens', 'total_tokens',
                'reasoning_tokens', 'cached_tokens') if key == 'usage' else
               ('cache_n', 'prompt_n', 'prompt_ms', 'prompt_per_token_ms', 'prompt_per_second',
                'predicted_n', 'predicted_ms', 'predicted_per_token_ms', 'predicted_per_second'))
    fields = data.get(key) if isinstance(data, dict) else None
    if not isinstance(fields, dict):
        return {}
    result = {k: v for k, v in fields.items() if k in allowed and type(v) in (int, float)
              and v >= 0 and (type(v) is int or math.isfinite(v))}
    if key == 'usage':
        details = fields.get('completion_tokens_details')
        tokens = details.get('reasoning_tokens') if isinstance(details, dict) else None
        if type(tokens) is int and tokens >= 0:
            result['reasoning_tokens'] = tokens
    return result


def _digest(key, answer):
    encoded = json.dumps([key, answer], ensure_ascii=False, allow_nan=False,
                         sort_keys=True, separators=(',', ':')).encode('utf8')
    return hashlib.sha256(encoded).hexdigest()


def receipt(path, result):
    message = result['choices'][0]['message']
    public = {k: message[k] for k in ('content', 'role') if k in message}
    answer = dict(choices=[dict(finish_reason='stop', message=public)])
    for key in ('usage', 'timings'):
        if key in result:
            answer[key] = metrics(result, key)
    return dict(answer=answer, sha256=_digest(path.stem, answer))


def restore(path, record, payload):
    if not isinstance(record, dict) or set(record) != {'answer', 'sha256'}:
        return None
    answer = record['answer']
    try:
        if record['sha256'] == _digest(path.stem, answer) and assess(answer, payload)['reusable']:
            return answer
    except (TypeError, ValueError, RecursionError):
        pass
    return None
