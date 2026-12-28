"""Run a portable editing job and publish progress and evidence."""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / 'engine'
BUNDLED_MODEL_PROFILE = Path('qwen4/profile.json')
MEDIA_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.mxf', '.m4v', '.avi'}
EPISODE_FOLDER = re.compile(r'(?:第\s*([0-9]+)\s*[集话]|(?:EP(?:ISODE)?\s*)?([0-9]+))', re.I)
EPISODE_FILE = re.compile(r'^(?:第\s*)?([0-9]+)\s*(?:[集话]|[-－_]\s*[0-9]+)')


def parse_episodes(selection):
    values = set()
    for item in re.split(r'[,，、\s]+', str(selection).strip()):
        if not item:
            continue
        match = re.fullmatch(r'(\d+)(?:[-－~～至](\d+))?', item)
        if not match:
            raise ValueError('集数请写成 1-5、1,3,5 或 1-3,5。')
        first, last = int(match[1]), int(match[2] or match[1])
        if not 1 <= first <= last <= 999:
            raise ValueError('集数需为 1–999 的正整数，范围从小到大。')
        values.update(range(first, last+1))
    if not values:
        raise ValueError('请选择要处理的集数。')
    return sorted(values)


def collect_media(root, numbers):
    grouped = {number: [] for number in numbers}
    root_episode = EPISODE_FOLDER.fullmatch(root.name)
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() not in MEDIA_EXTENSIONS or not path.is_file():
            continue
        direct = path.resolve()
        if not direct.is_relative_to(root):
            continue
        directories = path.relative_to(root).parts[:-1]
        matched = next((m for part in reversed(directories) if (m:=EPISODE_FOLDER.fullmatch(part))),root_episode)
        if matched:
            number = int(matched[1] or matched[2])
        elif match := EPISODE_FILE.match(path.stem):
            number = int(match[1])
        elif len(numbers) == 1 and not directories:
            number = numbers[0]
        else:
            continue
        if number in grouped:
            grouped[number].append(str(direct))
    return [dict(episode=str(number), media=str(root), media_files=sorted(set(files)),
                 **({'media_error':f'没有找到第{number}集的视频。请核对素材目录和文件名。'} if not files else {}))
            for number,files in grouped.items()]


def input_path(settings, key, label, *, directory=False, optional=False):
    value = str(settings.get(key,'')).strip()
    if not value and optional:
        return None
    path = Path(value).expanduser().resolve()
    if not value or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f'{label}不存在或不可读取：{value}')
    return str(path)


def profile_from_file(filename):
    source = Path(filename)
    profile = json.loads(source.read_text(encoding='utf-8-sig'))
    if not isinstance(profile,dict) or not isinstance(profile.get('label'),str) or not profile['label'].strip():
        raise ValueError('实验模型配置需要 label 字段。')
    for field in ('server','model','projection'):
        original = profile.get(field)
        path = (source.parent/str(original)).resolve()
        if not original or not path.is_file():
            raise ValueError(f'实验模型缺少可读的 {field} 文件：{path}')
        profile[field] = str(path)
    arguments = profile.get('arguments',[])
    permitted = {'--ple','--model-ngram','--load-mode','--lazy-mode','--ngram-load-mode','--n-cpu-moe',
                 '--cpu-moe','--override-tensor','-ot','--gpu-layers','-ngl','--ctx-size','-c','--threads','-t',
                 '--batch-size','-b','--ubatch-size','-ub','--reasoning','--image-max-tokens','--image-min-tokens',
                 '--cache-type-k','--cache-type-v','-ctk','-ctv','-fa','--flash-attn','--no-mmproj-offload',
                 '--spec-type','--spec-draft-n-max','--spec-draft-n-min','--draft-max','-md','--model-draft',
                 '--moe-expert-cache','--moe-expert-cache-mib','--no-warmup','--fit','--threads-batch',
                 '--no-ui','--cache-ram','--moe-cache-mib','--moe-cache-cpu-share'}
    if (not isinstance(arguments,list) or any(not isinstance(v,str) or '\x00' in v for v in arguments)
            or any(v.startswith('-') and not re.fullmatch(r'-\d+',v) and v.split('=',1)[0] not in permitted
                   for v in arguments)):
        raise ValueError('实验模型参数含有未识别的选项。')
    if 'template_options' in profile and not isinstance(profile['template_options'],dict):
        raise ValueError('实验模型 template_options 需要是 JSON 对象。')
    return profile


def bundled_model_profile(installation):
    # The component picker supports moving the offline engine away from the
    # workbench. A stale profile next to the launcher must not shadow that choice.
    for directory in dict.fromkeys((Path(installation), ROOT)):
        config = directory/'autoedit'/BUNDLED_MODEL_PROFILE
        if config.is_file():
            return profile_from_file(config)
    return None


def read_picture_fixes(filename):
    data=json.loads(Path(filename).read_text(encoding='utf-8-sig'))
    if not isinstance(data,list):
        raise ValueError('画面修正文件应为 JSON 数组。')
    for row in data:
        if (not isinstance(row,dict) or type(row.get('episode')) is not int or row['episode']<1
                or not isinstance(row.get('reason'),str) or not row['reason'].strip()):
            raise ValueError('画面修正需注明集数和画面说明。')
        for field in ('from','source'):
            spec=row[field]
            if not isinstance(spec,dict) or not isinstance(spec.get('path'),str) or not spec['path'].strip():
                raise ValueError('画面修正需提供素材路径。')
            path=Path(spec['path'])
            if path.is_absolute() or path.drive or '..' in path.parts:
                raise ValueError('画面修正使用素材目录内的相对路径。')
            if type(spec.get('in_frame')) is not int or spec['in_frame']<0:
                raise ValueError('画面修正使用从零开始的源帧序号。')
        if type(row['from'].get('out_frame')) is not int or row['from']['out_frame']<=row['from']['in_frame']:
            raise ValueError('画面修正出点需晚于入点。')
    return data


def build_job(settings, home):
    installation = Path(input_path(settings,'installation','小吱工具箱离线组件目录',directory=True))
    script = Path(input_path(settings,'script','剧本'))
    if script.suffix.lower() not in {'.docx','.txt'}:
        raise ValueError('剧本需要是 DOCX 或 UTF-8 TXT。')
    media = Path(input_path(settings,'media_root','分集素材目录',directory=True))
    if home.is_relative_to(media):
        raise ValueError('任务输出请选择素材目录之外的位置。')
    plan_only = settings.get('plan_only') is True
    mode = settings.get('analysis_mode','balanced')
    if mode not in ('balanced','thorough','ultra'):
        raise ValueError('未知的剪辑分析模式。')
    if mode == 'ultra' and settings.get('model_api') is None:
        raise ValueError('超精细模式仅用于外接模型，请先启用模型 API。')
    resolve_home = (input_path(settings,'resolve_home','DaVinci Resolve 安装目录',directory=True)
                    if not plan_only else str(settings.get('resolve_home') or ''))
    model_root = installation / 'autoedit'
    component_paths = {'ffmpeg':installation/'runtime'/'ffmpeg.exe','ffprobe':installation/'runtime'/'ffprobe.exe',
                       'model_root':model_root,'plugin_scripts':ENGINE/'resolve_components'/'scripts'}
    for label,component in component_paths.items():
        if not component.exists():
            raise ValueError(f'离线组件缺少 {label}：{component}')
    if not plan_only and not (Path(resolve_home)/'fusionscript.dll').is_file():
        raise ValueError('达芬奇安装目录需要包含 fusionscript.dll。')

    numbers = parse_episodes(settings.get('episode_selection',''))
    bundled = None
    if settings.get('model_api') is None and not settings.get('model_profile_file'):
        from engine.bundled_readiness import checked_bundled_profile
        bundled = checked_bundled_profile(installation)
    output = home / '成品'
    output.mkdir(exist_ok=True)
    episodes = collect_media(media,numbers)
    if all(item.get('media_error') for item in episodes):
        raise ValueError('没有匹配所选集数的源片。素材应按「第 N 集」目录或「N-场次-镜头」文件名排列。')
    cache = Path(settings.get('cache_root') or ROOT/'数据'/'证据').expanduser().resolve()
    cache.mkdir(parents=True,exist_ok=True)
    job = dict(id=uuid4().hex,title=str(settings.get('title') or script.stem).strip(),script=str(script),
               output_dir=str(output),status_file=str(home/'status.json'),plan_only=plan_only,episodes=episodes,
               resolve_home=resolve_home,project_mode='new',allow_project_switch=True,analysis_mode=mode,
               sound_root=str(installation/'sounds'),evidence_cache=str(cache/'source-v1'),
               music_history_root=str(Path(settings.get('history_root') or cache.parent/'配乐记录').resolve()),
               **{key:str(value) for key,value in component_paths.items()})
    for key,label in [('subtitle_template','字幕模板'),('tail_template','尾帧模板')]:
        path = input_path(settings,key,label,optional=True)
        if path:
            job[key] = path
    # Only the planner knows which audio roles need to use their manual fallback.
    for key in ('music_file','sfx_file'):
        if settings.get(key):
            job[key] = str(Path.cwd() / os.path.expanduser(settings[key]))
    if settings.get('model_api') is not None:
        from engine.model_api import checked_profile
        job['model_profile'] = checked_profile(settings['model_api'])
    elif settings.get('model_profile_file'):
        job['model_profile_file'] = input_path(settings,'model_profile_file','实验模型配置')
        job['model_profile'] = profile_from_file(job['model_profile_file'])
    elif bundled is not None:
        job['model_profile'] = bundled
    if settings.get('picture_fixes_file'):
        job['picture_fixes']=[fix for fix in read_picture_fixes(input_path(settings,'picture_fixes_file','画面修正清单'))
                              if fix['episode'] in numbers]
        job['picture_inputs']=[str((media/fix['source']['path']).resolve()) for fix in job['picture_fixes']]
        job['picture_root']=str(media)
    from engine.model_policy import configure_job
    return configure_job(job)


def own_worker(work):
    from engine.task_recovery import own_worker as lock
    return lock(work)


def refresh_missing_media(job, work):
    """Only retry material discovery for initially empty, unplanned episodes."""
    from engine.task_recovery import episode_directory
    episodes = job.get('episodes') or []
    missing = {}
    for row in episodes:
        if not row.get('media_error') or row.get('media_files') or not row.get('media'):
            continue
        number = int(row['episode'])
        if (episode_directory(work, row['episode']) / '剪辑决定.json').exists():
            continue
        root = Path(row['media']).resolve()
        missing.setdefault(root, {})[number] = row
    for root, pending in missing.items():
        if not root.is_dir():
            continue
        # Keep the original multi-episode context. A lone missing episode
        # must never inherit every unnumbered file at the root of a batch.
        for fresh in collect_media(root, [int(row['episode']) for row in episodes]):
            target = pending.get(int(fresh['episode']))
            if target is not None and fresh['media_files']:
                target['media_files'] = fresh['media_files']
                target.pop('media_error', None)
                print(f'已补齐第{target["episode"]}集的素材。', flush=True)


def launch(settings_filename, resume_native=False, resume=False, resolve_home=None):
    settings = json.loads(settings_filename.read_text(encoding='utf-8-sig'))
    # Credentials are only accepted by the dedicated desktop bridge, never in job files.
    for key in ('apiKey', 'api_key', 'model_api_key'):
        settings.pop(key, None)
    if resolve_home:
        settings['resolve_home']=resolve_home
    output_value = str(settings.get('output_root','')).strip()
    if not output_value:
        raise ValueError('请选择存放任务的输出目录。')
    output = Path(output_value).expanduser().resolve()
    supplied = settings.get('job_dir')
    home = Path(supplied).expanduser().resolve() if supplied else output/(
        datetime.now().strftime('自动剪辑_%Y%m%d_%H%M%S_')+uuid4().hex[:8])
    if home.parent != output:
        raise ValueError('任务目录应直接位于所选的输出目录中。')
    home.mkdir(parents=True,exist_ok=True)
    work = home/'工作记录'
    work.mkdir(exist_ok=True)
    sys.path[:0] = [str(ENGINE), str(ROOT)]
    from local_evidence import save
    from run_job import run_owned

    with own_worker(work):
        return run_locked(settings,home,work,resume_native,resume,save,run_owned)


def run_locked(settings,home,work,resume_native,resume,save,main):
    config=work/'job.json'
    status_file=home/'status.json'
    if resume_native or resume:
        from engine.task_recovery import episode_directory, resume_flag
        previous=json.loads(status_file.read_text(encoding='utf-8-sig'))
        job=json.loads(config.read_text(encoding='utf-8-sig'))
        if Path(job['status_file']).resolve()!=status_file or not job.get('id') or job['id']!=previous.get('id'):
            raise ValueError('任务状态和保存的剪辑配置不匹配。')
        action = resume_flag(previous, job)
        if resume_native and action != '--resume-native':
            raise ValueError('请先完成该任务的剪辑决定，再写入达芬奇。')
        if resume and action != '--resume':
            raise ValueError('此任务状态无需续跑。')
        # A status left at running can be recovered only after the preceding
        # worker releases the lock, for example after Windows was restarted.
        (work/'cancel.requested').unlink(missing_ok=True)
    elif config.exists():
        raise ValueError('该任务已存在，请选择新的输出任务目录。')
    try:
        if resume_native:
            for item in job.get('episodes') or [job]:
                directory=episode_directory(work,item['episode']) if job.get('episodes') else work
                plan=directory/'剪辑决定.json'
                if not plan.is_file():
                    raise ValueError(f'第{item["episode"]}集缺少已通过核对的剪辑决定。')
            job['resolve_home']=input_path(settings,'resolve_home','DaVinci Resolve 安装目录',directory=True)
            # Write intent before changing job.json. A power loss on either
            # side of that write must leave an unambiguous recovery action.
            save(status_file, dict(previous, state='running', native_pending=True,
                                   message='剪辑决定已保存，正在准备写入达芬奇。'))
            job['plan_only']=False
        elif resume:
            refresh_missing_media(job, work)
            if not job.get('plan_only') and settings.get('resolve_home'):
                job['resolve_home']=input_path(settings,'resolve_home','DaVinci Resolve 安装目录',directory=True)
            if not job.get('model_profile'):
                profile = bundled_model_profile(Path(job['model_root']).parent)
                if profile:
                    job['model_profile'] = profile
        else:
            job=build_job(settings,home)
            save(work/'输入设置.json',settings)
        save(config,job)
        os.environ['XIAOZHI_MODEL_CACHE']=str(Path(job['evidence_cache']).parent/'模型缓存')
        print(f'任务目录 {home}',flush=True)
        return main(work)
    except Exception as error:
        failure=dict(previous if (resume_native or resume) else {},state='failed',progress=0,message=str(error))
        failure.setdefault('episodes', [])
        failure.pop('native_pending', None)
        if config.is_file():
            failure['id']=job['id']
        save(status_file,failure)
        raise


def cli():
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings',required=True,type=Path)
    resume=parser.add_mutually_exclusive_group()
    resume.add_argument('--resume-native',action='store_true',help='仅将该任务已通过核对的计划写入工程')
    resume.add_argument('--resume',action='store_true',help='继续未完成的任务并复用已通过核对的计划')
    parser.add_argument('--resolve-home',help='续跑已保存计划时指定达芬奇安装目录')
    args=parser.parse_args()
    if args.resolve_home and not (args.resume or args.resume_native):
        parser.error('--resolve-home 需要与 --resume 或 --resume-native 一起使用')
    try:
        return launch(args.settings,args.resume_native,args.resume,args.resolve_home)
    except (OSError,ValueError,KeyError,TypeError) as error:
        print(str(error),file=sys.stderr,flush=True)
        return 1


if __name__=='__main__':
    raise SystemExit(cli())
