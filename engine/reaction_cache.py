"""Checked, local-only picture cutaways. Never persist a prompt or a board."""
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import local_evidence as evidence
import model_policy
import model_transport
import shot_cache


# Bump on a change to eligibility, sampling or the receipt contract. The complete
# prepared request below additionally binds the actual prompt, schema and JPEG.
REVISION = 'reaction-v10'


def _digest(value):
    wire = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(wire.encode('utf-8')).hexdigest()


def _sources(by_path, views):
    """A path, a cached picture key or a timestamp alone cannot prove a source."""
    result = {}
    complete = True
    for view in views:
        if not view or view['path'] in result:
            continue
        path = view['path']
        row = by_path.get(path, {})
        digest, state = row.get('hash'), row.get('source_state')
        if state is not None and tuple(state) != evidence.file_state(path):
            raise ValueError('核对反应镜头期间原片发生了变化')
        if (state is None or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)
                or not row.get('fps') or not row.get('n')):
            complete = False
            continue
        picture = row.get('picture_evidence') or {}
        if picture.get('_source_key', digest) != digest:
            raise ValueError('反应镜头的逐帧证据与原片不一致')
        result[path] = [digest, tuple(state), str(row['fps']), row['n'], picture.get('schema_version')]
    return result if complete else None


def _paths(job, work, key):
    own = work / ('reaction_' + key + '.json')
    shared = None
    if (job.get('evidence_cache') and not job.get('_score_workspace')
            and model_policy.bundled_local(job)):
        try:
            shared = evidence.cache_path(job, REVISION, key)
        except OSError:
            pass  # A locked optional cache must not remove a candidate.
    return own, shared


def _lookup(own, shared, work, profile, valid):
    # Do not mask a damaged or inaccessible per-job receipt with a second copy.
    path, kind = own, 'work'
    try:
        own.lstat()
    except FileNotFoundError:
        if shared is None:
            return None, 'miss'
        path, kind = shared, 'shared'
    except OSError:
        return None, 'miss'
    answer = shot_cache.restore(path, work, profile, valid)
    return (answer, kind) if answer is not None else (None, 'miss')


def decide(job, work, by_path, model, inputs, build_payload, open_request, allowed, report):
    """Rebuild identical evidence before touching either local receipt."""
    original, clip, beat, incoming, outgoing = inputs
    views = (incoming, original, clip, outgoing, beat.get('listener'))
    profile = job['model_profile']
    def snapshot():
        if job.get('_cancel_file'):
            from native.state import check_cancel
            check_cancel(job, work)
        sources = _sources(by_path, views)
        if sources is None:
            return None
        if evidence.model_identity(Path(job['model_root']), profile, job=job) != model:
            raise ValueError('核对反应镜头期间模型发生了变化')
        return sources, evidence.asset_identity(job['ffmpeg']), evidence.model_can_use_gpu(job)

    def verify():
        if snapshot() != before:
            raise ValueError('核对反应镜头期间读取条件发生了变化')

    def valid(value):
        if not shot_cache.picture(value):
            return False
        # picture() checks completeness. Also reject out-of-schema enum values
        # even if a cache file was re-signed by an incompatible writer.
        response = dict(choices=[dict(finish_reason='stop', message=dict(content=json.dumps(value)))])
        return model_transport.valid_cached_result(response, payload) and allowed(value, beat)

    stats = report.setdefault('picture_cache', dict(work=0, shared=0, miss=0, bypass=0,
                                                   lookup_s=0., request_s=0.))
    started = perf_counter()
    before = snapshot()
    payload = build_payload(job, *inputs)
    verify()
    verdict, kind = None, 'bypass'
    if before is not None:
        configured = model_policy.configure_job(dict(job))['model_profile']
        prepared = model_policy.prepare_request(configured, payload)
        key = _digest([REVISION, model, str(job.get('episode', '')), before, inputs, _digest(prepared)])
        own, shared = _paths(job, work, key)
        verdict, kind = _lookup(own, shared, work, profile, valid)
        verify()
    elapsed = perf_counter() - started
    stats['lookup_s'] = round(stats['lookup_s'] + elapsed, 6)
    stats[kind] += 1
    if verdict is not None:
        if kind == 'shared':
            shot_cache.store(own, verdict, valid)
        label = '本任务' if kind == 'work' else '同源缓存'
        print(f'反应镜头 · 已复用{label}的完整判断，核对用时 {elapsed:.3f} 秒', flush=True)
        return verdict

    started = perf_counter()
    try:
        verdict = shot_cache.answer(open_request(), job, payload)
    finally:
        stats['request_s'] = round(stats['request_s'] + perf_counter() - started, 6)
    verify()
    if before is not None and valid(verdict):
        shot_cache.store(own, verdict, valid)
        if shared is not None:
            shot_cache.store(shared, verdict, valid)
    return verdict
