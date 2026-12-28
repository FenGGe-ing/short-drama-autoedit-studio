"""Job-local policy for the bundled two-part Qwen4 model. No network or model loading."""
from pathlib import Path

if __package__:
    from .model_api import is_api
else:
    from model_api import is_api


CONTEXT = {'balanced': 16384, 'thorough': 32768}
BUDGET = {'off': 0, 'low': 256, 'high': 768, 'xhigh': 1280}
ANSWER_MARGIN = 64
SIMPLE = frozenset({'camera_decision', 'heard_variants', 'music_locations'})
TURNING_POINTS = frozenset({'script_links', 'story_focus', 'story_contrast', 'music_sections', 'music_narrative',
                            'music_cues'})
VISUAL_CACHE = frozenset({'camera_decision', 'camera_detail'})
_MODEL = 'Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
_SHARD = 'Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf'


def argument_files(profile):
    """The portable --ple is relative to the server's working directory."""
    args = profile.get('arguments', [])
    for i, token in enumerate(args):
        option, sep, value = token.partition('=')
        if option in ('--ple', '--model-ngram', '--model-draft', '-md'):
            if not sep:
                if i + 1 == len(args):
                    raise ValueError('模型参数缺少对应的文件。')
                value = args[i + 1]
            yield option, (Path(profile['server']).parent / value).resolve()


def _bundled(profile):
    # Never identify a model by its display name or merely by "Qwen4".
    if not profile or not all(profile.get(k) for k in ('server', 'model', 'projection')):
        return False
    server = Path(profile['server'])
    root = server.parent.parent
    return (root.name.lower() == 'qwen4' and root.parent.name.lower() == 'autoedit'
            and server == root / 'runtime' / 'llama-server.exe'
            and Path(profile['model']) == root / 'models' / _MODEL
            and Path(profile['projection']) == root / 'models' / 'mmproj-F16.gguf'
            and [p for arg, p in argument_files(profile) if arg == '--ple']
            == [(root / 'models' / _SHARD).resolve()])


def bundled_local(job):
    profile = job.get('model_profile')
    return bool(not job.get('model_profile_file')
                and not is_api(profile) and _bundled(profile))


def local_scoring(job):
    """Only use the compact schemas with the portable offline scoring profile."""
    return bool(job.get('_score_workspace') and bundled_local(job))


def host_profile(job):
    """Attach runtime controls only to our host, never to saved jobs or decision keys."""
    profile = job.get('model_profile')
    if (not profile or job.get('model_profile_file') or is_api(profile)
            or profile.get('_analysis_mode') not in CONTEXT or not _bundled(profile)):
        return profile
    return dict(profile, _edit_local=not job.get('_score_workspace'),
                _host_cancel=job.get('_cancel_file'))


def placement_overrides(args):
    """The portable host only honors the last -ot, so combine the intended placements."""
    overrides = [args[i+1] for i,v in enumerate(args[:-1]) if v == '-ot']
    if len(overrides)<2:
        return list(args)
    values = [v for i,v in enumerate(args) if v!='-ot' and (not i or args[i-1]!='-ot')]
    return [*values, '-ot', ','.join(overrides)]


def _server_args(arguments, mode, *, scoring=False):
    # Remove both split and --option=value forms, including duplicate legacy flags.
    args = []
    it = iter(arguments)
    for arg in it:
        option, sep, _ = arg.partition('=')
        if option in ('-c', '--ctx-size', '--reasoning', '--reasoning-budget'):
            if not sep:
                next(it, None)
        else:
            args.append(arg)
    # A batch uses one host. Per-request budgets below can be smaller, including zero.
    ceiling = BUDGET['low' if mode == 'balanced' else 'xhigh']
    if scoring:
        args = placement_overrides(args)
    return args + ['--ctx-size', str(CONTEXT[mode]),
                   '--reasoning', 'on', '--reasoning-budget', str(ceiling)]


def configure_job(job):
    """Idempotent after loading a job/profile. Keep the credential-bound API dict intact."""
    mode = job.get('analysis_mode', 'balanced')
    profile = job.get('model_profile')
    if mode not in (*CONTEXT, 'ultra'):
        raise ValueError('无法识别分析模式。')
    if is_api(profile):
        return job
    if mode == 'ultra':
        raise ValueError('超精细模式仅支持已授权的外接模型 API。')
    if not job.get('model_profile_file') and _bundled(profile):
        scoring = bool(job.get('_score_workspace'))
        args = _server_args(profile.get('arguments', []), mode, scoring=scoring)
        if (profile.get('_analysis_mode') != mode or args != profile.get('arguments')
                or bool(profile.get('_score_local')) != scoring):
            job['model_profile'] = dict(profile, arguments=args, _analysis_mode=mode, _score_local=scoring)
    return job


def cache_scope(job):
    """Missing scope defaults to this episode for API jobs. Empty is distinct from missing."""
    scope = job.get('_script_scope')
    if '_script_scope' not in job and is_api(job.get('model_profile')):
        scope = (job.get('episode', ''),)
    if scope is not None:
        scope = sorted(set(map(str, scope if isinstance(scope, (tuple, list, set, frozenset)) else [scope])))
    key = [job.get('analysis_mode', 'balanced'), scope]
    if is_api(job.get('model_profile')) and job.get('_api_episode') is not None:
        if __package__:
            from . import api_episode
        else:
            import api_episode
        if api_episode.active(job):
            key.append(api_episode.cache_scope(job))
    return key


def schema_name(payload):
    return ((payload.get('response_format') or {}).get('json_schema') or {}).get('name')


def merge_template(profile, payload):
    options = (profile or {}).get('template_options')
    if not options:
        return payload
    return dict(payload, chat_template_kwargs={**options, **(payload.get('chat_template_kwargs') or {})})


def prepare_request(profile, payload, *, critical=False):
    """Only local generation and cache validation use the editor's token budgets."""
    if is_api(profile):
        # Several editors build a common request for both backends. Exclude
        # local budgets from remote cache keys and downstream cutoff checks.
        return {key: value for key, value in payload.items()
                if key not in ('max_tokens', 'max_input_tokens', 'max_output_tokens',
                               'max_completion_tokens', 'reasoning_budget_tokens')}
    data = merge_template(profile, payload)
    mode = (profile or {}).get('_analysis_mode')
    if mode not in CONTEXT or not _bundled(profile):
        return data
    name = schema_name(data)
    if mode == 'balanced':
        effort = 'off' if name in SIMPLE and not critical else 'low'
    else:
        effort = 'xhigh' if critical or name in TURNING_POINTS else 'high'
    budget = BUDGET[effort]
    answer = data.get('max_tokens')
    if type(answer) is not int or answer <= 0:
        raise ValueError('模型判断需要正整数答案预算。')
    # Legacy editors all used enable_thinking=False. The actual step policy wins.
    options = dict(data.get('chat_template_kwargs') or {}, enable_thinking=bool(budget), reasoning_effort=effort)
    return dict(data, chat_template_kwargs=options, reasoning_budget_tokens=budget,
                max_tokens=answer + budget + (ANSWER_MARGIN if budget else 0))
