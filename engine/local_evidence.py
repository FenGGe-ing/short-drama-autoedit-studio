"""Media probing, local speech timestamps and bounded visual choices for one episode."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
import base64
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave
from fractions import Fraction
if __package__:
    from . import local_inference, model_answer, model_policy, model_transport
    from .model_api import is_api
else:
    import local_inference, model_answer, model_policy, model_transport
    from model_api import is_api


# A pooled server outlives the episode that opened it. Keep this label on
# the caller only. It must never become part of a prompt, job or cache key.
_request_episode = ContextVar("request_episode", default=None)


def save(path, obj):
    # Keep the atomic write in the same directory without repeating a long cache key.
    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def clean(s):
    return "".join(re.findall(r"[\u3400-\u9fffA-Za-z0-9]", s)).lower()


def natural(path):
    return [int(x) if x.isdigit() else x.casefold() for x in re.split(r"(\d+)",path.name)]


def local_env(root):
    cache = Path(os.environ["XIAOZHI_MODEL_CACHE"]) if os.environ.get("XIAOZHI_MODEL_CACHE") else (
        Path(os.environ.get("LOCALAPPDATA") or Path.home())/"小吱工具箱"/"cache"/"autoedit")
    return dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", LLAMA_ARG_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false", HF_HOME=str(cache/"huggingface"),
                NUMBA_CACHE_DIR=str(cache/"numba"), TORCH_HOME=str(cache/"torch"))


def media_files(job):
    media = Path(job["media"]).resolve(strict=True)
    extensions = {".mov", ".mp4", ".mkv", ".m4v", ".avi", ".mxf"}
    if "media_files" in job:
        # The selector has already grouped this episode across all cards and folders.
        # Consume its exact list, even if other episodes share the same media root.
        files = []
        for value in job["media_files"]:
            source = Path(value).resolve(strict=True)
            if media not in source.parents or source.suffix.lower() not in extensions or not source.is_file():
                raise ValueError(f"本集素材已移动或超出所选目录：{source}")
            files.append(source)
    else:
        # Previously saved jobs recorded one flat, validated episode directory.
        files = [p for p in media.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    files.sort(key=natural)
    if not files:
        raise ValueError("单集目录里没有可读的视频")
    return files


def file_state(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def asset_identity(path):
    return [str(Path(path).resolve()), *file_state(path)]


def cache_path(job, namespace, identity, suffix='.json'):
    value=job.get('evidence_cache')
    if not value:
        return None
    root=Path(value).parent/namespace
    root.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(json.dumps(identity,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest()
    return root/(key+suffix)


def _unique_json_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('JSON 含重复字段。')
    return result


def _finite_json_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('JSON 含非有限数值。')
    return value


def cached_json(path):
    if path:
        try:
            return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_json_fields,
                              parse_float=_finite_json_number, parse_constant=_finite_json_number)
        except (OSError, ValueError, RecursionError):
            pass
    return None


def fingerprint(path):
    before = file_state(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if file_state(path) != before:
        raise ValueError(f'读取期间素材发生变化：{path.name}')
    return path, digest, before


def _valid_probe(probe, tools):
    if (not isinstance(probe, dict) or probe.get('tools') != tools
            or type(probe.get('frames')) is not int or probe['frames'] <= 0
            or type(probe.get('sound')) is not bool or not isinstance(probe.get('fps'), str)):
        return False
    try:
        return Fraction(probe['fps']) > 0
    except (ValueError, ZeroDivisionError):
        return False


def _valid_pcm(path):
    """Check the PCM format and last sample without rescanning the audio."""
    try:
        with wave.open(str(path), 'rb') as stream:
            if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
                return False
            if stream.getnframes():
                stream.setpos(stream.getnframes() - 1)
                return len(stream.readframes(1)) == 2
            return True
    except (FileNotFoundError, EOFError, wave.Error, ValueError, RuntimeError):
        return False


def probe_source(job, entry, cache_root):
    p, digest, before = entry
    cache = cache_root / digest
    cache.mkdir(parents=True, exist_ok=True)
    probe_cache = cache / 'probe_v1.json'
    tools = [asset_identity(job[name]) for name in ('ffprobe', 'ffmpeg')]
    probe = cached_json(probe_cache)
    if not _valid_probe(probe, tools):
        meta = json.loads(subprocess.check_output([job["ffprobe"],"-v","error","-show_streams","-show_format","-of","json",str(p)]))
        v = next((s for s in meta["streams"] if s["codec_type"]=="video" and not s.get("disposition",{}).get("attached_pic")), None)
        if not v: raise ValueError(f"无法读取画面轨 {p.name}")
        fps = Fraction(v["r_frame_rate"])
        if fps <= 0: raise ValueError(f"找不到原片帧率 {p.name}")
        ave = Fraction(v["avg_frame_rate"])
        if ave and abs(fps-ave)/fps>.002: raise ValueError(f"本版需要恒定帧率素材，请先转换 {p.name}")
        if not v.get("nb_frames","").isdigit():
            count=subprocess.check_output([job["ffprobe"],"-v","error","-select_streams","V:0","-count_frames",
                        "-show_entries","stream=nb_read_frames","-of","csv=p=0",p],text=True).strip()
        else: count=v["nb_frames"]
        n=int(count)
        if n<=0: raise ValueError(f"源视频没有可用帧 {p.name}")
        sound=any(s["codec_type"]=="audio" for s in meta["streams"])
        probe = dict(tools=tools, fps=str(fps), frames=n, sound=sound, size=[v.get('width'), v.get('height')])
        if file_state(p) != before:
            raise ValueError(f'读取媒体属性期间素材发生变化：{p.name}')
        save(probe_cache, probe)
    fps = Fraction(probe['fps'])
    n = int(probe['frames'])
    sound = probe['sound']
    wav = cache / 'source.wav'
    if sound and not _valid_pcm(wav):
        tmp = cache / f'source.{uuid.uuid4().hex}.writing.wav'
        try:
            subprocess.run([job["ffmpeg"],"-v","error","-nostdin","-y","-i",p,"-map","0:a:0","-ac","1","-ar","16000","-c:a","pcm_s16le",tmp],check=True)
            if file_state(p) != before:
                raise ValueError(f'提取原声期间素材发生变化：{p.name}')
            if not _valid_pcm(tmp):
                raise ValueError(f'原声提取结果不完整：{p.name}')
            tmp.replace(wav)
        finally:
            tmp.unlink(missing_ok=True)
    if file_state(p) != before:
        raise ValueError(f'提取证据期间素材发生变化：{p.name}')
    return dict(path=str(p), hash=digest, fps=fps, n=n, duration=float(n/fps), cache=cache,
                wav=wav if sound else None, source_state=before, size=probe.get('size'))


def gather(job, work):
    cache_root = Path(job['evidence_cache']) if job.get('evidence_cache') else work / 'source_evidence'
    with ThreadPoolExecutor(max_workers=4) as workers:
        entries = {}
        # A repeated selector entry need not read a large file twice. Distinct
        # paths and subsequent gathers still require a fresh content digest.
        for entry in workers.map(fingerprint, dict.fromkeys(media_files(job))):
            entries.setdefault(entry[1], entry)
        return list(workers.map(lambda entry: probe_source(job, entry, cache_root), entries.values()))


def _use_gpu():
    import torch
    if os.environ.get("XIAOZHI_AUTOEDIT_DEVICE","").lower()=="cpu" or not torch.cuda.is_available():
        return False
    try:
        # Leave room for Resolve; only one model is resident during each stage.
        free, _ = torch.cuda.mem_get_info()
        return free >= 3 * 1024**3
    except (OSError, RuntimeError):
        return False


# The original portable release wrote unversioned lists. Only these two
# shipped revisions can establish compatibility for those legacy results.
_SPEECH_MODELS = (
    ('Qwen3-ASR-0.6B', '5eb144179a02acc5e5ba31e748d22b0cf3e303b0'),
    ('Qwen3-ForcedAligner-0.6B', 'c7cbfc2048c462b0d63a45797104fc9db3ad62b7'),
)


def _speech_models(root):
    """Inspect model files once per batch, without reading multi-GB weights."""
    root = Path(root).resolve()
    sources = cached_json(root / 'model-sources.json')
    sources = {s.get('repo'): s for s in sources if isinstance(s, dict)
               and isinstance(s.get('repo'), str)} if isinstance(sources, list) else {}
    models = []
    for name, revision in _SPEECH_MODELS:
        folder = root / 'asr' / 'models' / name
        states = {p.name: file_state(p) for p in sorted(folder.glob('*'))
                  if p.suffix.lower() in ('.json', '.txt', '.safetensors', '.bin', '.model') and p.is_file()}
        source = sources.get('Qwen/' + name, {})
        identity = [str(folder), source.get('revision'), states]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        legacy_since = None
        manifest = source.get('files')
        if source.get('revision') == revision and isinstance(manifest, list):
            sizes = {item['file']: item.get('bytes') for item in manifest
                     if isinstance(item, dict) and isinstance(item.get('file'), str) and item['file'] != 'README.md'}
            if 'model.safetensors' in states and sizes == {k: v[0] for k, v in states.items()}:
                legacy_since = max(v[1] for v in states.values())
        elif not states and not sources and not (root / 'asr' / 'models').exists():
            # A cache-only reader can still inspect old evidence without a model installation.
            legacy_since = 0
        models.append((key, legacy_since))
    return models


def _speech_stamp(path, value, models):
    digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return dict(source=path.parent.name, models=[key for key, _ in models], sha256=digest)


def _save_speech(path, value, models):
    # Keep the list format used by subtitle and audit readers. Publish the
    # stamp first so a partial or concurrent update cannot look like legacy data.
    save(path.with_suffix('.identity.json'), _speech_stamp(path, value, models))
    save(path, value)


def _read_speech(path, models):
    value = cached_json(path)
    if not isinstance(value, list):
        return None
    stamp = path.with_suffix('.identity.json')
    if stamp.is_file():
        return value if cached_json(stamp) == _speech_stamp(path, value, models) else None
    try:
        modified = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None
    return value if all(since is not None and since <= modified for _, since in models) else None


def _speech_units(row, models):
    units = _read_speech(row['cache'] / 'speech_v1.json', models)
    if not isinstance(units, list):
        return None
    # The aligner writes four decimal places after clipping to source duration.
    limit = round(row['duration'], 4)
    for item in units:
        if (not isinstance(item, list) or len(item) != 3
                or not isinstance(item[0], str) or len(item[0]) != 1 or not clean(item[0])
                or type(item[1]) not in (int, float) or type(item[2]) not in (int, float)
                or not 0 <= item[1] <= item[2] <= limit):
            return None
    return units


def _transcript_windows(path, samples, models):
    """The transcription pass partitions the entire mono track, including silence."""
    windows = _read_speech(path, models[:1])
    if not isinstance(windows, list):
        return None
    cursor = 0
    for item in windows:
        if (not isinstance(item, dict) or not isinstance(item.get('text'), str)
                or type(item.get('first')) is not int or item['first'] != cursor
                or type(item.get('last')) is not int or not cursor < item['last'] <= samples):
            return None
        cursor = item['last']
    return windows if cursor == samples else None


def speech(rows, root, *, force_cpu=False, transcriber=None):
    unique = {}
    for row in rows:
        unique.setdefault(row['cache'], row)
    missing = []
    models = _speech_models(root) if any(row['wav'] for row in unique.values()) else []
    for row in unique.values():
        units = _speech_units(row, models) if row['wav'] else []
        if units is None:
            missing.append(row)
        else:
            row['units'] = units
    if missing:
        (transcriber or recognize)(missing, root, force_cpu=force_cpu)
    for row in rows:
        row['units'] = unique[row['cache']]['units']


def recognize(rows, root, *, force_cpu=False):
    import torch
    if not force_cpu and _use_gpu():
        try:
            _speech(rows,root,True)
            return
        except RuntimeError as exc:
            if not (isinstance(exc,torch.cuda.OutOfMemoryError) or
                    any(s in str(exc).lower() for s in ("cuda", "cudnn", "cublas", "no kernel image"))):
                raise
            print("语音模型显卡计算不可用，继续使用本机 CPU。",flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    _speech(rows,root,False)


def _speech(rows, root, cuda):
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel,Qwen3ForcedAligner
    torch.set_num_threads(min(6,os.cpu_count() or 4))
    opts=dict(device_map="cuda:0" if cuda else "cpu",dtype=torch.bfloat16 if not cuda or torch.cuda.is_bf16_supported() else torch.float16,
              attn_implementation="sdpa",local_files_only=True)
    models=root/"asr/models"
    model_keys = _speech_models(root)
    batch_size=3 if cuda else 1
    asr=None
    pending=[]
    transcripts=[]
    windows_by_cache={}

    def transcribe_pending():
        nonlocal asr
        if not pending:
            return
        if asr is None:
            asr=Qwen3ASRModel.from_pretrained(str(models/"Qwen3-ASR-0.6B"),max_inference_batch_size=batch_size,
                                               max_new_tokens=384,**opts)
        with torch.inference_mode():
            results=asr.transcribe(audio=[audio for _,audio in pending],language='Chinese')
        if len(results)!=len(pending):
            raise RuntimeError('语音识别返回的批量行数不完整')
        for (item,_),result in zip(pending,results):
            item['text']=result.text.strip()
        pending.clear()

    for r in rows:
        saved=r["cache"]/"asr_v1.json"
        if not r["wav"]: continue
        with sf.SoundFile(r["wav"]) as wav:
            windows = _transcript_windows(saved, len(wav), model_keys)
            if windows is not None:
                windows_by_cache[r['cache']] = windows
                continue
            windows = []
            rate=wav.samplerate
            while wav.tell()<len(wav):
                first=wav.tell()
                pcm=wav.read(rate*25,dtype="float32")
                if len(pcm)==0: break
                if wav.tell()<len(wav):
                    frame=rate//25
                    region=pcm[rate*22:rate*25].reshape(-1,frame)
                    index=int(np.argmin(np.mean(region**2,axis=1)))
                    pcm=pcm[:rate*22+index*frame+frame//2]
                    wav.seek(first+len(pcm))
                item=dict(first=first,last=first+len(pcm),text='')
                windows.append(item)
                if float(np.max(abs(pcm)))>.002:
                    pending.append((item,(pcm,rate)))
                    if len(pending)>=batch_size:
                        transcribe_pending()
        windows_by_cache[r['cache']] = windows
        transcripts.append((r,saved,windows))
    transcribe_pending()
    if transcripts and _speech_models(root)[:1] != model_keys[:1]:
        raise ValueError('转写期间识别模型发生变化，请重新识别')
    for r,saved,windows in transcripts:
        _save_speech(saved, windows, model_keys[:1])
        print("已转写 "+Path(r["path"]).name,flush=True)
    del asr
    gc.collect()
    if cuda: torch.cuda.empty_cache()
    align=None
    worklist=[]
    pending=[]

    def align_pending():
        nonlocal align
        if not pending:
            return
        if align is None:
            align=Qwen3ForcedAligner.from_pretrained(str(models/"Qwen3-ForcedAligner-0.6B"),**opts)
        with torch.inference_mode():
            results=align.align(audio=[item[3] for item in pending],text=[item[2]['text'] for item in pending],language='Chinese')
        if len(results)!=len(pending):
            raise RuntimeError('词时码对齐返回的批量行数不完整')
        for (row,units,window,(_,rate)),result in zip(pending,results):
            origin=window['first']/rate
            for word in result.items:
                low=min(row['duration'],max(0,origin+word.start_time))
                high=min(row['duration'],max(low,origin+word.end_time))
                units.extend([char,round(low,4),round(high,4)] for char in clean(word.text))
        pending.clear()

    for r in rows:
        cache=r["cache"]/"speech_v1.json"
        cached = _speech_units(r, model_keys)
        if cached is not None:
            r["units"] = cached
            continue
        units=[]
        if r["wav"]:
            with sf.SoundFile(r["wav"]) as wav:
                for window in windows_by_cache[r['cache']]:
                    if not clean(window["text"]): continue
                    wav.seek(window["first"])
                    pcm=wav.read(window["last"]-window["first"],dtype="float32")
                    pending.append((r,units,window,(pcm,wav.samplerate)))
                    if len(pending)>=batch_size:
                        align_pending()
        worklist.append((r,cache,units))
    align_pending()
    if worklist and _speech_models(root) != model_keys:
        raise ValueError('对齐期间语音模型发生变化，请重新识别')
    for r,cache,units in worklist:
        _save_speech(cache, units, model_keys)
        r["units"]=units
        print("已核对词时码 "+Path(r["path"]).name,flush=True)
    align=None
    gc.collect()
    if cuda: torch.cuda.empty_cache()


def _visual_samples(row, groups, mode='balanced', *, external=False):
    if __package__:
        from .visual_sampling import samples
    else:
        from visual_sampling import samples
    return samples(row, groups, mode, external=external)


def _verify_visual_source(row):
    state = row.get('source_state')
    if state is not None and file_state(row['path']) != tuple(state):
        raise ValueError(f"读取视觉参考帧时素材发生变化：{Path(row['path']).name}")


def montage(row, ff, samples):
    from PIL import Image,ImageDraw
    _verify_visual_source(row)
    ids=sorted({f for f,_ in samples})
    if not ids or ids[0] < 0 or ids[-1] >= row.get('n', ids[-1] + 1):
        raise ValueError('视觉参考帧超出原片范围')
    exp="+".join("eq(n\\,%d)"%i for i in ids)
    filt=f"select={exp},scale=216:252:force_original_aspect_ratio=decrease,pad=216:252:(ow-iw)/2:(oh-ih)/2"
    raw=subprocess.check_output([ff,"-v","error","-xerror","-nostdin","-i",row["path"],"-map","0:V:0","-an","-vf",filt,"-fps_mode","passthrough",
                                 "-frames:v",str(len(ids)),"-pix_fmt","rgb24","-threads","1","-f","rawvideo","pipe:1"])
    _verify_visual_source(row)
    size=216*252*3
    if len(raw)!=len(ids)*size: raise ValueError("读取视觉参考帧失败")
    frames={f:raw[i*size:(i+1)*size] for i,f in enumerate(ids)}
    sheet=Image.new("RGB",(216*4,274*math.ceil(len(samples)/4)))
    draw=ImageDraw.Draw(sheet)
    for i,(f,label) in enumerate(samples):
        x,y=216*(i%4),274*(i//4)
        sheet.paste(Image.frombytes("RGB",(216,252),frames[f]),(x,y+20))
        draw.text((x+3,y+2),f"{label} F{f} {float(f/row['fps']):.2f}s",fill="white")
    tmp=io.BytesIO()
    sheet.save(tmp,"JPEG",quality=83)
    return tmp.getvalue()


def visual(job, rows, timeline_script, work, warnings, *, groups=None):
    """Spend image calls on material that could change the selected edit."""
    if __package__:
        from .native.state import CancelledError
        from .picture_join import hard_cuts
    else:
        from native.state import CancelledError
        from picture_join import hard_cuts
    model_policy.configure_job(job)
    mode = job.get('analysis_mode', 'balanced')
    chosen = {}
    for group in groups or []:
        chosen.setdefault(group['row']['path'], []).append(group)
    for selection in chosen.values():
        selection.sort(key=lambda g: g['a'])
    pending = []
    for row in rows:
        row['visual'] = {}
        row['visual_details'] = []
        selected = chosen.get(row['path'])
        if mode in ('thorough', 'ultra') or groups is None:
            pending.append(row)
        elif selected and (selected[0]['a'] >= .9 or row['duration'] - selected[-1]['b'] >= 1
                           or hard_cuts(row) or any(b['a'] - a['b'] >= .8 for a, b in zip(selected, selected[1:]))):
            pending.append(row)
    if not pending or not job.get('model_profile'):
        return dict(method=mode, clips_considered=len(rows), clips_opened=0)
    records = [dict(source=Path(row['path']).name, status='review') for row in pending]
    try:
        _visual(job, pending, timeline_script, work, warnings, model_can_use_gpu(job), chosen, records)
    except CancelledError:
        raise
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        hint = str(exc) if isinstance(exc, model_transport.ModelApiError) else ''
        warnings.append('画面模型未完成，未核实的素材沿用同期画面并标记复核。' + hint)
    confirmed = sum(item['status'] in ('cached', 'confirmed') for item in records)
    return dict(method=mode, clips_considered=len(rows), clips_opened=len(pending),
                clips_confirmed=confirmed, failed=confirmed < len(pending), clips=records)


def model_paths(root, profile=None):
    if not profile:
        raise FileNotFoundError(f'本地剪辑模型配置不可用：{root}')
    return tuple(Path(profile[name]).resolve(strict=True) for name in ('server', 'model', 'projection'))


def model_identity(root, profile=None, *, job=None):
    """A job-aware identity also binds higher-level decisions to mode and script scope."""
    if job is not None:
        current = dict(job)
        if profile is not None:
            current['model_profile'] = profile
        model_policy.configure_job(current)
        return [model_identity(root, current.get('model_profile')), model_policy.cache_scope(current)]
    if is_api(profile):
        return model_transport.cache_identity(profile)
    server, model, projection = model_paths(root, profile)
    paths = [server, model, projection, *(p for _, p in model_policy.argument_files(profile))]
    # The portable server is a small launcher. Both its implementation and the
    # second weight shard can change while the launcher and first shard stay put.
    paths.extend(sorted(p for p in server.parent.glob('*.dll')
                        if p.name.lower().startswith(('llama-server-impl.', 'llama-common.', 'llama.',
                                                      'ggml', 'mtmd.', 'cublas', 'cudart'))))
    files = []
    for path in paths:
        info = path.stat()
        files.append([str(path), info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino])
    return ['local-model-v3', files, profile.get('arguments', []), profile.get('template_options', {}),
            profile.get('_analysis_mode')]


class ModelPool:
    """One owned server for a batch after speech has released GPU memory."""
    def __init__(self, work):
        self.work = work
        self.context = None
        self.request = None
        self.key = None

    def close(self):
        if self.context is not None:
            context, self.context = self.context, None
            self.request = self.key = None
            context.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def use(self, root, cuda, profile, cache_root):
        key = (root, cuda, json.dumps(model_identity(root, profile), sort_keys=True), cache_root,
               profile.get('_edit_local'), profile.get('_host_cancel'))
        if key != self.key:
            self.close()
            context = vision_session(root, self.work, cuda, profile=profile, cache_root=cache_root)
            self.request = context.__enter__()
            self.context, self.key = context, key
        try:
            yield self.request
        except (OSError, RuntimeError, subprocess.SubprocessError):
            self.close()
            raise


def model_can_use_gpu(job):
    if is_api(job.get("model_profile")) or job.get('_planning_cpu'):
        return False
    pool = job.get('_model_pool')
    return pool.key[1] if pool and pool.key else os.environ.get('XIAOZHI_AUTOEDIT_DEVICE','').lower()!='cpu'


def _save_answer(destination, result):
    try:
        save(destination, model_answer.receipt(destination, result))
    except (OSError, ValueError):
        # A full or locked cache must not trigger a second paid request.
        pass


@contextmanager
def task_model(job, work, cuda):
    model_policy.configure_job(job)
    root = Path(job['model_root']).resolve()
    profile = job.get('model_profile')
    pool = job.get('_model_pool')
    remote = is_api(profile)
    with ExitStack() as stack:
        send = active_identity = None

        def request(route, payload, *, critical=False):
            nonlocal send, active_identity
            # A window can take minutes. Check the batch flag before starting
            # another inference, including when a shared model is still alive.
            if job.get('_cancel_file'):
                if __package__:
                    from .native.state import check_cancel
                else:
                    from native.state import check_cancel
                check_cancel(job, work)
            payload = model_policy.prepare_request(profile, payload, critical=critical)
            session = None
            if remote and job.get('_api_episode') is not None:
                if __package__:
                    from . import api_episode
                else:
                    import api_episode
                if api_episode.active(job):
                    session = api_episode
                    name = model_policy.schema_name(payload)
                    if name not in session.ROUNDS:
                        return session.subdecision(job, payload)
            destination = None
            # The visual layer validates its own observations and decides whether to retry.
            if job.get('evidence_cache') and model_policy.schema_name(payload) not in model_policy.VISUAL_CACHE:
                identity = model_identity(root, profile)
                if not remote:
                    # A long session can span a replacement of a shard or a DLL. Check
                    # metadata only, then release a stale host before the next miss.
                    current = json.dumps(identity, sort_keys=True)
                    if active_identity is not None and active_identity != current and send is not None:
                        stack.close()
                        send = None
                    active_identity = current
                key = [identity, model_policy.cache_scope(job), route, payload]
                try:
                    destination = cache_path(job, 'model-requests-v3', key)
                except OSError:
                    pass
                cached = model_answer.restore(destination, cached_json(destination), payload)
                if cached is not None:
                    if remote:
                        model_transport.validate_cached_access(Path(work), profile)
                    if session:
                        session.record_lookup(job, name, True)
                    return cached
            if remote:
                if session:
                    session.record_lookup(job, name, False)
                result = model_transport.request(profile, payload, Path(work))
            else:
                if send is None:
                    host = model_policy.host_profile(job)
                    if not cuda and host is not profile:
                        # Only the managed host returned by host_profile is ours to place.
                        # Keep custom profiles and the original request/cache key unchanged.
                        host = dict(host, arguments=local_inference.cpu_arguments(host))
                    context=(pool.use(root,cuda,host,None) if pool else vision_session(root,work,cuda,profile=host))
                    send=stack.enter_context(context)
                token = _request_episode.set(job.get("episode"))
                try:
                    result=send(route,payload)
                finally:
                    _request_episode.reset(token)
            check = model_answer.assess(result, payload)
            if check['truncated']:
                raise ValueError('模型输出被截断，不能使用本次判断。')
            if destination and check['reusable']:
                _save_answer(destination, result)
            return result

        yield request


def _local_timing(work, profile, data, result, check, elapsed, *, host=None):
    name = model_policy.schema_name(data)
    options = data.get('chat_template_kwargs') or {}
    effort = options.get('reasoning_effort')
    budget = data.get('reasoning_budget_tokens')
    maximum = data.get('max_tokens')
    entry = dict(schema=name if isinstance(name, str) and re.fullmatch('[a-zA-Z0-9_]{1,64}', name) else None,
                 seconds=round(elapsed, 3), usage=model_answer.metrics(result, 'usage'),
                 timings=model_answer.metrics(result, 'timings'), **check)
    if host is not None:
        entry.update(host, finished_at_ms=time.time_ns() // 1_000_000)
        episode = _request_episode.get()
        if type(episode) in (int, str) and re.fullmatch(r"[0-9]{1,6}", str(episode)):
            entry["episode"] = str(episode)
    choices = result.get('choices') if isinstance(result, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get('message')
        for field, key in (('reasoning_content', 'think_chars'), ('content', 'answer_chars')):
            if isinstance(message, dict) and isinstance(message.get(field), str):
                entry[key] = len(message[field])
    if type(maximum) is int:
        entry['max_tokens'] = maximum
        if profile.get('_analysis_mode') in model_policy.CONTEXT and type(budget) is int:
            entry.update(analysis_mode=profile['_analysis_mode'], reasoning_budget_tokens=budget,
                         context_tokens=model_policy.CONTEXT[profile['_analysis_mode']],
                         answer_budget_tokens=maximum - budget - (model_policy.ANSWER_MARGIN if budget else 0),
                         reasoning_effort=effort if effort in model_policy.BUDGET else None)
    try:
        with (work/'模型请求测时.jsonl').open('a', encoding='utf-8') as timing:
            timing.write(json.dumps(entry) + '\n')
    except OSError:
        pass


def _gpu_memory_mib():
    """Optional, read-only probe of Windows' NVIDIA adapter, in MiB."""
    if os.name != 'nt' or not os.environ.get('SystemRoot'):
        return None
    tool = Path(os.environ['SystemRoot']) / 'System32' / 'nvidia-smi.exe'
    try:
        response = subprocess.run(
            [str(tool), '--query-gpu=memory.free,memory.total', '--format=csv,noheader,nounits'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            check=True, timeout=3, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        rows = response.stdout.decode('ascii').strip().splitlines()
        if len(rows)==1:
            free,total = map(int,rows[0].split(','))
            if 0 <= free <= total and total > 0:
                return free,total
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    return None


def _scoring_arguments(profile, memory, *, reserve=False, text_only=False):
    """Choose weight residency only, keeping image size, context and answer budgets intact."""
    args = list(profile['arguments'])
    index = args.index('--moe-cache-mib') + 1
    ceiling = int(args[index])
    # 32K/Q8 on the portable 8 GiB card: ~3.5 GiB before experts. Text can
    # return the projector's ~1 GiB to Resolve and to the expert cache.
    free = memory[0] if memory else 0
    if reserve or text_only or free < 3500:
        args.append('--no-mmproj-offload')
        if reserve or not memory:
            cache = 512 if not memory or free >= 3700 else 256
        elif free < 3500:
            cache = 256
        elif free < 3900:
            cache = 512
        elif free < 4250:
            cache = 768
        elif free < 4750:
            cache = 1024
        else:
            cache = 1536
    else:
        # Favor the GPU projector even with a smaller expert cache. Three
        # full-resolution contact sheets cost much more on CPU than one.
        cache = next(size for threshold,size in (
            (5800,1536), (5080,1024), (4700,768), (4270,512), (3980,384), (0,256)
        ) if free >= threshold)
        # The output tensor is cheaper to evaluate on CPU than three full
        # image sheets. Keep one combined override so earlier placements survive.
        if free<3750 and '-ot' in args:
            args[args.index('-ot')+1]+=',^output[.]weight=CPU'
    args[index] = str(min(ceiling,cache))
    return args, int(args[index])


def _slow_prefill(result):
    """Ignore short prompts, prefix hits and absent telemetry."""
    timing = model_answer.metrics(result,'timings')
    return timing.get('prompt_n',0)>=1024 and 0<timing.get('prompt_per_second',0)<100


@contextmanager
def _edit_session(root, work, profile, cache_root):
    """Keep one host across episodes. Change placement only between completed requests."""
    with ExitStack() as stack:
        send = placement = None
        slow = fast = recoveries = 0
        def request(route, data=None):
            nonlocal send, placement, slow, fast, recoveries
            previous = None
            if (send is not None and slow >= 2 and recoveries < 2
                    and (placement[0] > 512 or recoveries == 0 or fast >= 2)):
                slow = 0
                current = _gpu_memory_mib()
                # A slow CPU, first image or heavy concurrent computation alone
                # does not justify throwing away a healthy GPU cache.
                if not placement[1] and current and current[0] < 1024:
                    print(f'本地剪辑 · 长输入处理速度下降，可用显存 {current[0]} MiB。'
                          '当前判断已完成，下一次请求将重新分配显存。', flush=True)
                    recoveries += 1
                    previous = placement
                    send = None
                    stack.close()
            if send is None:
                fast = slow = 0
                memory = _gpu_memory_mib()
                args, placement = local_inference.edit_arguments(profile, memory, previous=previous)
                detail = f'{memory[0]} / {memory[1]} MiB' if memory else '读数不可用'
                device = 'CPU' if placement[1] else 'GPU'
                print(f'本地剪辑 · 可用显存 {detail} · 专家缓存 {placement[0]} MiB · 图像编码 {device}',flush=True)
                send = stack.enter_context(_vision_process(root, work, True, profile, cache_root, args))
            try:
                result = send(route, data)
            except urllib.error.HTTPError:
                # The local host replied. A rejected payload is not a dead connection.
                raise
            except OSError:
                # The picture pass may catch the error inside the same 'with'.
                # Never hand the next shot a dead transport. The caller decides
                # whether this particular item can be retried.
                send = None
                slow = 0
                stack.close()
                raise
            if data is not None and not placement[1]:
                # A cold first image can also be slow. Require a second slow
                # sample unless this very host already sustained high rates
                # and then lost more than half its throughput.
                timing = model_answer.metrics(result,'timings')
                rate = timing.get('prompt_per_second',0) if timing.get('prompt_n',0)>=1024 else 0
                slow = slow+1 if 0<rate<100 else 0
                if fast>=2 and 0<rate<70:
                    slow = 2
                if rate>=150:
                    fast += 1
            return result
        yield request


@contextmanager
def vision_session(root, work, cuda, *, profile=None, cache_root=None):
    """Only one owned loopback server may be alive at a time."""
    arguments = (profile or {}).get('arguments', ())
    if cuda and profile and profile.get('_edit_local') and '--moe-cache-mib' in arguments:
        with _edit_session(root, work, profile, cache_root) as send:
            yield send
        return
    if not (cuda and profile and profile.get('_score_local') and '--moe-cache-mib' in arguments):
        with _vision_process(root,work,cuda,profile,cache_root,arguments) as send:
            yield send
        return

    with ExitStack() as stack:
        send = None
        slow = 0
        recovered = ready_for_text = False
        def request(route,data=None):
            nonlocal send,slow,recovered,ready_for_text
            # The music pass reads the observations and measured dialogue,
            # not the images. Change once at that boundary if memory is tight.
            music = model_policy.schema_name(data or {})=='music_sections'
            recover = not recovered and slow>=2
            if send is None or recover or (music and not ready_for_text):
                # Do not interrupt or repeat any request, including a cached one.
                stack.close()
                if recover:
                    recovered = True
                    print('本地配乐音效 · 连续两组输入处理较慢，减少显存占用后继续。',flush=True)
                memory = _gpu_memory_mib()
                args,size = _scoring_arguments(profile,memory,reserve=recovered,text_only=music)
                cpu_projection = '--no-mmproj-offload' in args
                ready_for_text = music or cpu_projection or size>=1024
                detail = f'{memory[0]} / {memory[1]} MiB' if memory else '读数不可用'
                device = 'CPU' if cpu_projection else 'GPU'
                print(f'本地配乐音效 · 可用显存 {detail} · 专家缓存 {size} MiB · 图像编码 {device}',flush=True)
                send = stack.enter_context(_vision_process(root,work,cuda,profile,cache_root,args))
                slow = 0
            result = send(route,data)
            if not recovered and data is not None:
                slow = slow+1 if _slow_prefill(result) else 0
            return result
        yield request


@contextmanager
def _vision_process(root, work, cuda, profile, cache_root, arguments):
    """Share the portable, loopback-only vision host with targeted shot checks."""
    process=None
    def stop():
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=20)

    def cancellation():
        if __package__:
            from .native.state import check_cancel
        else:
            from native.state import check_cancel
        check_cancel({'_cancel_file':profile['_host_cancel']},work)

    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
        exe, model, projection = model_paths(root, profile)
        identity = model_identity(root, profile) if cache_root else None
        if cache_root:
            cache_root.mkdir(parents=True, exist_ok=True)
        managed = ["--offline","--host","127.0.0.1","--port",str(port),"--parallel","1"]
        args = [str(exe), "-m", str(model), "--mmproj", str(projection), *arguments, *managed]
        host = None
        if profile.get('_edit_local') or profile.get('_score_local'):
            host = dict(host_id=uuid.uuid4().hex[:12], device="gpu" if cuda else "cpu",
                        image_device="gpu" if cuda and "--no-mmproj-offload" not in arguments else "cpu")
            for option, value in zip(arguments, arguments[1:]):
                if option == "--moe-cache-mib" and re.fullmatch(r"[0-9]{1,6}", str(value)):
                    host['expert_cache_mib'] = int(value)
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        endpoint=f"http://127.0.0.1:{port}"
        def request(route, data=None):
            start = time.perf_counter()
            cache = None
            if data is not None:
                # task_model has already reserved the answer. Direct callers can also
                # pass a configured profile. Never add the reasoning allowance twice.
                data = (model_policy.merge_template(profile, data) if 'reasoning_budget_tokens' in data
                        else model_policy.prepare_request(profile, data))
                # The local grammar visits properties in wire order. In the
                # timeline pass ask for observations before selecting their cues.
                ordered = (profile.get('_score_local') and
                           model_policy.schema_name(data)=='timeline_sound_spots')
                payload = json.dumps(data, ensure_ascii=False, sort_keys=not ordered, allow_nan=False).encode('utf-8')
                if cache_root and model_policy.schema_name(data) not in model_policy.VISUAL_CACHE:
                    prefix = json.dumps(['direct-v3', identity], ensure_ascii=False, sort_keys=True).encode('utf-8')
                    digest = hashlib.sha256(prefix+b'\0'+route.encode('ascii')+b'\0'+payload).hexdigest()
                    cache = cache_root / (digest+'.json')
                    result = model_answer.restore(cache, cached_json(cache), data)
                    if result is not None:
                        return result
            else:
                payload = None
            req=urllib.request.Request(endpoint+route,data=payload,
                                       headers={"Content-Type":"application/json"})
            # On a CPU a full narrative chunk can take several minutes.
            timeout = (80 if cuda else max(100, data.get('max_tokens',0)//2)) if data else 1
            # A contact sheet plus the full response schema can exceed 80 s
            # during a GPU load spike. Keep health checks at one second.
            if data and cuda and (data.get('reasoning_budget_tokens') or model_policy.schema_name(data) in (
                    'sound_spots','timeline_sound_spots','script_links','story_focus','story_contrast')):
                timeout = max(150, data.get('max_tokens', 0) // 12)
                if profile.get('_score_local'):
                    timeout = max(360,timeout)
            def receive(limit):
                with opener.open(req,timeout=limit) as res:
                    return json.load(res, object_pairs_hook=_unique_json_fields,
                                     parse_float=_finite_json_number, parse_constant=_finite_json_number)

            if data and profile.get('_edit_local') and (cuda or profile.get('_host_cancel')):
                try:
                    result = local_inference.request_with_progress(
                        receive, work=work, timeout=timeout, stop=stop,
                        check_cancel=cancellation if profile.get('_host_cancel') else None)
                except TimeoutError:
                    print(f'本地剪辑 · 等待模型 {time.perf_counter()-start:.0f} 秒后超时，'
                          '本次判断未完成。', flush=True)
                    raise
            else:
                result = receive(timeout)
            if data is not None:
                check = model_answer.assess(result, data)
                _local_timing(work, profile, data, result, check, time.perf_counter() - start, host=host)
                if data.get('response_format') and not check['valid']:
                    if check['truncated']:
                        raise ValueError('本地模型输出被截断，不能使用本次判断。')
                    raise ValueError('本地模型未返回完整且符合字段要求的判断。')
                if cache and check['reusable']:
                    _save_answer(cache, result)
            return result
        watch_cancel = profile.get('_edit_local') and profile.get('_host_cancel')
        if watch_cancel:
            cancellation()
        with (work/"vision_backend.log").open("a",encoding="utf8") as log:
            process=subprocess.Popen(args,cwd=exe.parent,stdout=log,stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            deadline=time.monotonic()+90
            while time.monotonic()<deadline:
                if watch_cancel:
                    cancellation()
                if process.poll() is not None: raise RuntimeError("本地视觉模型进程退出")
                try:
                    if request("/health").get("status")=="ok": break
                except (OSError, ValueError): pass
                time.sleep(.2)
            else: raise RuntimeError("本地视觉模型未就绪")
            yield request
    finally:
        stop()


def _valid_visual_decision(decision):
    return (isinstance(decision, dict) and set(decision) == {'start', 'end', 'silent_use', 'note'}
            and all(decision[key] in ('tight', 'normal', 'hold') for key in ('start', 'end'))
            and decision['silent_use'] in ('keep', 'drop', 'uncertain')
            and isinstance(decision['note'], str) and bool(decision['note'].strip()) and len(decision['note']) <= 30)


def _visual(job, rows, timeline_script, work, warnings, cuda, chosen, records):
    if __package__:
        from . import visual_review as review
        from .picture_join import hard_cuts
    else:
        import visual_review as review
        from picture_join import hard_cuts

    profile = job['model_profile']
    external = is_api(profile)
    model = model_identity(Path(job['model_root']), profile)
    mode = job.get('analysis_mode', 'balanced')
    try:
        allowed = review.authorized_sources(job) if external else None
    except review.ReviewNeeded as error:
        warnings.append(str(error) + '未发送画面，沿用同期画面并标记复核。')
        return
    decoder = asset_identity(job['ffmpeg'])
    with ExitStack() as stack:
        request = None
        for row, record in zip(rows, records):
            groups = chosen.get(row['path'], [])
            try:
                if allowed and not allowed(row['path']):
                    raise review.ReviewNeeded('素材不在本集外接授权范围内。')
                _verify_visual_source(row)
                samples = _visual_samples(row, groups, mode, external=external)
                record.update(samples=samples, frame_count=len(samples))
                if not samples:
                    raise review.ReviewNeeded('没有可核对的源帧。')
                cuts = [f for f in hard_cuts(row) if samples[0][0] < f <= samples[-1][0]]
                context = review.context_for(job, groups, timeline_script, cuts, external)
                schema = review.decision_schema(samples, mode)
                source = row.get('hash')
                original = row
                if not source or row.get('source_state') is None:
                    _, source, state = fingerprint(Path(row['path']))
                    original = dict(row, source_state=state)
                cache = review.cache_file(job, row, model, source, decoder, samples, schema, context)
                cached = cached_json(cache)
                if review.valid_receipt(cache, cached, _valid_visual_decision):
                    if external:
                        model_transport.validate_cached_access(work, profile)
                    _verify_visual_source(original)
                    row['visual'], row['visual_details'] = cached['decision'], cached['details']
                    record.update(status='cached', details=cached['details'])
                    continue

                def get_views(item):
                    _verify_visual_source(original)
                    views = review.native_views(original, job['ffmpeg'], item)
                    _verify_visual_source(original)
                    return views

                shot = montage(original, job['ffmpeg'], samples)
                if request is None:
                    request = stack.enter_context(task_model(job, work, cuda))
                decision, details = review.decide(request, shot, schema, samples, context, get_views, profile)
                if not _valid_visual_decision(decision):
                    raise review.ReviewNeeded('画面依据不完整。')
                if not groups and decision['silent_use'] == 'drop':
                    # A sparse board must never reject an angle it did not show.
                    edges = [0, *hard_cuts(row), row['n']]
                    if any(not any(a <= f < b for f, _ in samples) for a, b in zip(edges, edges[1:])):
                        raise review.ReviewNeeded('尚有未观察的源镜头。')
                _verify_visual_source(original)
                receipt = review.receipt(cache, decision, details)
                try:
                    save(cache, receipt)
                except OSError:
                    # The optional reuse layer is not a prerequisite for a valid
                    # observation. Still verify source state before using it.
                    _verify_visual_source(original)
                    record['cache_write_failed'] = True
                    warnings.append(record['source'] + ' 的画面缓存未能写入，本次采用已核实的判断。')
                row['visual'], row['visual_details'] = decision, details
                record.update(status='confirmed', details=details)
                print("已分析画面 " + record['source'], flush=True)
            except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as error:
                safe = isinstance(error, (review.ReviewNeeded, model_transport.ModelApiError))
                record['reason'] = str(error) if safe else '画面依据不足。'
                warnings.append(record['source'] + ' ' + record['reason'] + '沿用同期画面并标记复核。')
