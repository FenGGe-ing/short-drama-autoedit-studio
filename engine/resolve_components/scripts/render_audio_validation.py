"""Validate encoded delivery audio before publication; never changes audio.

One decode per audio stream feeds full-channel float PCM and peak meters in
parallel. PCM is counted in bounded chunks. The 4x oversampled peak meter keeps
sub-dB precision that ebur128's printed one-decimal summary alone cannot provide.
"""
from __future__ import annotations
import array
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import uuid

ALGORITHM='ffmpeg-ebur128-and-4x-swr-astats-full-channel-f32le:1'
POLICY={'maximum_true_peak_dbtp':0.0,'full_scale_sample_limit':0,
        'sample_at_or_over_full_scale':1.0,'all_audio_streams_and_channels':True}


class MeterUnavailable(ValueError):
    """The PCM decode completed, but its quality meter did not yield evidence."""


def delivery_audio_status(receipt):
    """Keep measurement truth separate from an authorized warning delivery."""
    if not isinstance(receipt, dict):
        return 'failed_audio_validation'
    if receipt.get('status') == 'passed':
        return 'exported'
    if receipt.get('status') == 'failed':
        # Peak failures are review findings, not render failures. Invalid float
        # audio remains corrupt media rather than a successful delivery.
        return ('failed_audio_validation' if receipt.get('nonfinite_sample_values', 0)
                else 'exported_with_warnings')
    if receipt.get('status') == 'unverified':
        reason = str(receipt.get('reason', '')).casefold()
        known_bad = ('missing or empty', 'no final audio stream', 'cannot verify every input audio stream',
                     'complete audio decode failed', 'no readable receipt')
        if receipt.get('failure_kind') == 'media_invalid' or any(text in reason for text in known_bad):
            return 'failed_audio_validation'
        # A native Complete job with a nonempty file can still be delivered for
        # human review when the measuring tool is unavailable; quality stays unknown.
        return 'exported_with_warnings'
    return 'failed_audio_validation'


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_audio_qa_marker(timeline, project_manager, receipt, checkpoint, *, timeline_uid, episode, variant):
    """Persist intent first, then native write/save/readback; never claim a pending marker as written."""
    from safe_markers import token_for, write_marker, read_markers, marker_payload
    code = 'final_audio_peak_exceeded' if receipt.get('status') == 'failed' else 'final_audio_measurement_pending'
    identity = f'{timeline_uid}:{episode}:{variant}:{code}'
    token = token_for('delivery-audio', identity)
    path = Path(checkpoint)
    ledger = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {'schema_version': 1, 'records': {}}
    previous = ledger['records'].get(token, {}).get('marker')
    problem = ('成片音频超峰，请人工复核' if code == 'final_audio_peak_exceeded'
               else '成片音频计量待核，请人工复核')
    note = f'UID={timeline_uid}; episode={episode}; code={code}; variant={variant}\n{problem}'
    row = {'timeline_uid': str(timeline_uid), 'episode': episode, 'variant': variant, 'code': code,
           'message': problem, 'audio_validation': receipt, 'marker': {'status': 'pending', 'token': token}}
    ledger['records'][token] = row
    _atomic_json(path, ledger)
    try:
        marker = write_marker(timeline, 0, 'Red', f'EP{episode} 音频待核', note, 1, token, previous)
        row['marker'] = marker
        if marker['status'] == 'verified':
            saved = bool(project_manager.SaveProject())
            marker['saved'] = saved
            if not saved:
                marker.update(status='pending', reason='project_save_failed_after_marker')
            elif marker_payload(read_markers(timeline).get(marker['at'], {})) != marker['payload']:
                marker.update(status='pending', reason='saved_marker_readback_failed')
            else:
                marker['saved_readback'] = True
    except Exception as error:
        row['marker'].update(status='pending', reason=str(error))
    _atomic_json(path, ledger)
    return dict(row['marker'], checkpoint=str(path))

def _sha(path):
    with open(path,'rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def configured_ffmpeg():
    value=os.environ.get('DRAMA_AUTO_EDIT_FFMPEG')
    if not value:
        portable=Path(__file__).resolve().parents[3]/'runtime'/'ffmpeg.exe'
        if portable.is_file():
            return portable
    if not value:
        settings=json.loads((Path(__file__).resolve().parents[1]/'assets/defaults.json').read_text(encoding='utf-8-sig'))
        value=settings.get('ffmpeg')
    if not value:raise ValueError('No configured FFmpeg executable')
    return Path(value)

def _tool(path):
    path=Path(path).resolve()
    if not path.is_file():raise ValueError('Configured FFmpeg executable is unavailable')
    result=subprocess.run([str(path),'-version'],capture_output=True,timeout=15)
    if result.returncode:raise ValueError('FFmpeg version lookup failed')
    lines=result.stdout.decode('utf-8','replace').splitlines()
    if not lines or not lines[0].startswith('ffmpeg version '):raise ValueError('Unexpected FFmpeg version output')
    return {'path':str(path),'sha256':_sha(path),'version':lines[0]}

def _channels(layout):
    layout=layout.strip().split('(')[0].strip()
    if layout=='mono':return 1
    if layout=='stereo':return 2
    match=re.fullmatch(r'(\d+)\.(\d+)',layout)
    if match:return int(match[1])+int(match[2])
    match=re.match(r'(\d+) channels?',layout)
    if match:return int(match[1])
    raise ValueError('Cannot verify full audio channel layout: '+layout)

def _streams(path,ffmpeg):
    result=subprocess.run([ffmpeg,'-hide_banner','-nostdin','-i',str(path)],capture_output=True,timeout=30)
    header=result.stderr.decode('utf-8','replace')
    rows=[]
    for match in re.finditer(r'^\s*Stream #0:(\d+).*?Audio:.*?,\s*(\d+) Hz,\s*([^,\r\n]+),',header,re.M):
        rows.append({'stream_index':int(match[1]),'sample_rate':int(match[2]),
                     'channels':_channels(match[3]),'channel_layout':match[3].strip()})
    total=len(re.findall(r'^\s*Stream #0:\d+.*?Audio:',header,re.M))
    if not rows or len(rows)!=total:raise ValueError('Cannot verify every input audio stream')
    return rows

def _measure(path,ffmpeg,stream,timeout):
    rate=stream['sample_rate']
    graph=(f"[0:{stream['stream_index']}]asplit=2[pcm][meter];"
           f"[meter]ebur128=peak=true,aresample={rate*4},"
           'astats=metadata=0:reset=0:measure_perchannel=none:measure_overall=Peak_level[metered]')
    command=[ffmpeg,'-hide_banner','-nostdin','-nostats','-xerror','-i',str(path),'-filter_complex',graph,
             '-map','[pcm]','-c:a','pcm_f32le','-f','f32le','pipe:1',
             '-map','[metered]','-f','null',os.devnull]
    count=full=nonfinite=0;maximum=0.0;carry=b'';timed_out=threading.Event()
    with tempfile.TemporaryFile() as log:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=log)
        def kill():
            timed_out.set()
            try:process.kill()
            except OSError:pass
        timer=threading.Timer(timeout,kill);timer.daemon=True;timer.start()
        try:
            while True:
                chunk=process.stdout.read(65536)
                if not chunk:break
                chunk=carry+chunk;length=len(chunk)//4*4;carry=chunk[length:]
                values=array.array('f');values.frombytes(chunk[:length])
                if sys.byteorder!='little':values.byteswap()
                count+=len(values)
                for value in values:
                    if not math.isfinite(value):nonfinite+=1;continue
                    magnitude=abs(value)
                    if magnitude>=1.0:full+=1
                    if magnitude>maximum:maximum=magnitude
            code=process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:process.kill();process.wait()
            process.stdout.close()
        log.seek(0);precise=[];summary=[];tail=[]
        for raw in log:
            line=raw.decode('utf-8','replace').strip()
            tail.append(line);tail=tail[-20:]
            match=re.search(r'Peak level dB:\s*(-?inf|[-+\d.]+)',line)
            if match:precise.append(match[1])
            match=re.fullmatch(r'Peak:\s*(-?inf|[-+\d.]+)\s*dBFS',line)
            if match:summary.append(match[1])
    if timed_out.is_set():raise ValueError('Audio validation timed out')
    if code or carry or not count or count%stream['channels']:
        raise ValueError('Complete audio decode failed: '+' | '.join(tail[-6:]))
    if len(precise)!=1 or not summary:
        raise MeterUnavailable('Required true-peak/oversampled peak meters did not complete')
    silence=maximum==0 and precise[0]=='-inf' and summary[-1]=='-inf'
    peak=None if silence else float(precise[0])
    rounded=None if silence else float(summary[-1])
    if not silence and (not math.isfinite(peak) or not math.isfinite(rounded)):
        raise MeterUnavailable('Peak meter returned an invalid value')
    # Never ignore ebur128 detecting a larger positive peak than the precise meter.
    native_peak=20*math.log10(maximum) if maximum else None
    peak=max(peak,rounded,native_peak) if peak is not None else None
    return {**stream,'decoded_sample_values':count,'decoded_samples_at_or_over_full_scale':full,
        'nonfinite_sample_values':nonfinite,'sample_peak_dbfs':native_peak,
        'true_peak_dbtp':peak,'ebur128_summary_true_peak_dbtp':rounded,'digital_silence':silence,
        'peak_algorithm':'4x native-rate swr oversampling + astats; ebur128 true peak cross-check'}

def _decision(rows):
    if not rows:return 'unverified'
    for row in rows:
        peak=row.get('true_peak_dbtp')
        if (type(row.get('decoded_sample_values')) is not int or row['decoded_sample_values']<=0
                or type(row.get('channels')) is not int or row['channels']<=0
                or type(row.get('decoded_samples_at_or_over_full_scale')) is not int
                or type(row.get('nonfinite_sample_values')) is not int):return 'unverified'
        if peak is None:
            if row.get('digital_silence') is not True:return 'unverified'
        elif type(peak) not in (int,float) or not math.isfinite(peak):return 'unverified'
        if (peak is not None and peak>0 or row['decoded_samples_at_or_over_full_scale']>0
                or row['nonfinite_sample_values']>0):return 'failed'
    return 'passed'

def validate_render_audio(path, *, ffmpeg=None, cache_dir=None, timeout=300, require_audio=True):
    """Return passed/failed/unverified, bound to final file bytes and tool identity.

Audio is required for deliverable videos. No-audio files never count as verified.
The optional require_audio argument is retained for callers to declare intent;
this gate intentionally requires measurable audio even when it is False.
"""
    receipt={'schema_version':1,'status':'unverified','path':str(Path(path).resolve()),
             'algorithm':ALGORITHM,'policy':dict(POLICY),'streams':[], 'cache_hit':False}
    try:
        path=Path(path).resolve()
        if not path.is_file() or not path.stat().st_size:raise ValueError('Rendered file is missing or empty')
        source_hash=_sha(path);tool=_tool(ffmpeg or configured_ffmpeg())
        receipt.update(source_sha256=source_hash,size_bytes=path.stat().st_size,tool=tool)
        algorithm_hash=_sha(__file__);receipt['algorithm_sha256']=algorithm_hash
        identity={'source_sha256':source_hash,'algorithm':ALGORITHM,'algorithm_sha256':algorithm_hash,'policy':POLICY,
                  'tool_sha256':tool['sha256'],'tool_version':tool['version']}
        cache_key=_digest(identity);receipt['cache_key']=cache_key
        cache_path=Path(cache_dir)/(cache_key+'.json') if cache_dir else None
        if cache_path and cache_path.is_file():
            cached=json.loads(cache_path.read_text(encoding='utf-8-sig'))
            if cached.get('cache_identity')==identity and _decision(cached.get('streams',[]))==cached.get('status'):
                receipt.update(copy.deepcopy(cached));receipt.update(path=str(path),tool=tool,cache_hit=True)
                return receipt
        streams=_streams(path,tool['path'])
        rows=[_measure(path,tool['path'],stream,timeout) for stream in streams]
        if _sha(path)!=source_hash:raise ValueError('Rendered file changed during audio validation')
        receipt.update(streams=rows,status=_decision(rows),audio_decoded=True,cache_identity=identity,
            true_peak_dbtp=max((r['true_peak_dbtp'] for r in rows if r['true_peak_dbtp'] is not None),default=None),
            decoded_samples_at_or_over_full_scale=sum(r['decoded_samples_at_or_over_full_scale'] for r in rows),
            nonfinite_sample_values=sum(r['nonfinite_sample_values'] for r in rows),
            audio_stream_count=len(rows),audio_channel_counts=[r['channels'] for r in rows])
        if cache_path:
            cache_path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=cache_path.parent,delete=False) as handle:
                json.dump(receipt,handle,ensure_ascii=False,indent=2,allow_nan=False);temporary=handle.name
            os.replace(temporary,cache_path)
    except Exception as error:
        receipt.update(status='unverified',reason=str(error))
        receipt['failure_kind'] = ('media_invalid' if any(text in str(error) for text in
            ('missing or empty', 'Cannot verify every input audio stream', 'Complete audio decode failed'))
            else 'measurement_unavailable')
    return receipt
