"""Cache only complete, decision-specific shot evidence, bound to its key."""
import hashlib
import json
import re

import model_answer
import model_policy
import model_transport
from local_evidence import cached_json, save


PICTURE_NOTE_LIMIT = 240


_DOUBT = re.compile(r'不确定|未确定|无法确认|看不清|不明确|难以辨|疑似|似乎|可能是|存疑|无法辨|不清楚|不太清')


def decision_job(job):
    # Generic request caches know nothing about uncertain object states,
    # unlocated actions or rejected timing. Only use the checked receipt.
    return dict(job,evidence_cache=None)


def answer(request,job,payload):
    response=request('/v1/chat/completions',payload)
    current=dict(job)
    model_policy.configure_job(current)
    prepared=model_policy.prepare_request(current.get('model_profile'),payload)
    check=model_answer.assess(response,prepared)
    if not check['reusable'] or check['field_limits']:
        raise ValueError('镜头判断未完整返回或达到输出上限，沿用原剪')
    return json.loads(response['choices'][0]['message']['content'])


def _signature(path,decision):
    encoded=json.dumps([path.stem,decision],sort_keys=True,ensure_ascii=False,
                       allow_nan=False,separators=(',',':')).encode('utf8')
    return hashlib.sha256(encoded).hexdigest()


def restore(path,work,profile,valid):
    item=cached_json(path)
    if not isinstance(item,dict) or set(item)!={'decision','sha256'}:
        return
    verdict=item['decision']
    try:
        if (not isinstance(verdict,dict) or item['sha256']!=_signature(path,verdict)
                or not valid(verdict)):
            return
    except (TypeError,ValueError,IndexError,KeyError,RecursionError):
        return
    model_transport.validate_cached_access(work,profile)
    return verdict


def store(path,verdict,valid):
    if not path or not isinstance(verdict,dict) or not valid(verdict):
        return
    try:
        save(path,dict(decision=verdict,sha256=_signature(path,verdict)))
    except (OSError,ValueError):
        pass  # A locked optional cache must not trigger a second request.


def _complete(text,limit):
    return isinstance(text,str) and bool(text.strip()) and len(text)<limit and not _DOUBT.search(text)


def picture(v):
    return (set(v)=={'original','subject','cause','entry','exit','note','choice','axis','reference',
                     'lips','reveal','visible_text','timing'}
            and all(isinstance(value,str) and value!='uncertain' for value in v.values())
            and _complete(v['note'],PICTURE_NOTE_LIMIT) and len(v['cause'])<16 and len(v['visible_text'])<28
            and v['timing'] in ('fits','enter_later','return_earlier')
            and v['choice'] in ('detail','reaction','keep'))


def action(v,remote,windows,available):
    if type(v.get('shot')) is not int or type(v.get('line')) is not int:
        return False
    if remote:
        return (set(v)=={'line','shot','note'} and _complete(v['note'],50)
                and v['line'] in available and 1<=v['shot']<=len(windows))
    observed=v.get('observed')
    if (set(v)!={'line','role','shot','end_shot','observed','note'} or type(v['end_shot']) is not int
            or not isinstance(observed,list) or len(observed)!=len(windows)
            or not all(_complete(s,22) for s in observed) or ' / '.join(observed)!=v['note']):
        return False
    return ((v['role']=='reject' and v['line']==v['shot']==v['end_shot']==0) or
            (v['role']=='match' and v['line'] in available
             and 1<=v['shot']<=v['end_shot']<=min(v['shot']+2,len(windows))))


def bridge(v):
    return (set(v)=={'a_object','b_observed','c_end_a','d_end_b','e_start_c','f_place','g_rest'}
            and _complete(v['a_object'],12) and _complete(v['b_observed'],40)
            and all(v[s] in ('front','back','open','closed') for s in ('c_end_a','d_end_b','e_start_c'))
            and v['f_place'] in ('same','different') and v['g_rest'] in ('resting','moving'))
