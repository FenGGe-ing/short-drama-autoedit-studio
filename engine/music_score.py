"""Spot local score cues against conformed dialogue, then render separate editable stems."""
import base64
from functools import lru_cache,partial
import hashlib
import os
import re
import shutil
import subprocess
import uuid
import zlib
from pathlib import Path


# Original music clips are imported as standalone audio by both writers.
# Video soundtracks may be decodable in FFmpeg but Resolve classifies them
# as video clips, and cannot verify them as the original audio recording.
_VIDEO_CONTAINERS = frozenset(('.mp4','.mov','.m4v','.mkv','.avi','.wmv','.webm','.mpeg','.mpg','.m2ts','.mts','.flv'))


def candidate_paths(job):
    batch = job.get('_batch_music_pool')
    if batch is not None:
        return batch.for_episode(job, job['_previous_music_paths'])
    return _prepare_candidates(job)


def _prepare_candidates(job, positions=None):
    explicit = job.get('music_file')
    if explicit and Path(explicit).suffix.lower() in _VIDEO_CONTAINERS:
        raise ValueError('指定配乐是视频文件。请改选可由达芬奇直接读回的独立音频文件，如 WAV、MP3 或 M4A。')
    pool = ([{'path':explicit,'category':str(Path(explicit).parent.name)}] if explicit else [])
    pool += list(job.get('music_candidates') or [])
    seen = set()
    choices = []
    for row in pool:
        name = row.get('path') if isinstance(row,dict) else None
        if not name:
            continue
        path = Path(name)
        if path.suffix.lower() in _VIDEO_CONTAINERS:
            continue
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        if positions is not None and not (explicit and not choices):
            positions[key] = len(choices)
        choice=dict(path=path, description=str(row.get('category',''))+' '+path.stem,
                    previous=positions is None and bool(row.get('previously_used')),
                    explicit=bool(explicit and not choices))
        # Reuse the identity already checked at library load. Do not hash the entire
        # library on every song search. The original path is still verified on write.
        for field in ('canonical_sha256','sha256'):
            digest=row.get(field)
            if isinstance(digest,str) and re.fullmatch('[a-fA-F0-9]{64}',digest):
                choice['recording_id']=digest.lower()
                break
        choices.append(choice)
    return choices


class BatchMusicPool:
    """Index one batch's fixed library once. History and reservations still vary per episode."""
    def __init__(self):
        self._rows = None
        self._positions = {}
        self.last_recordings = ()

    def remember_recordings(self, specs):
        """Keep only fingerprints from the last successful, nonempty score."""
        identities = {}
        for row in specs:
            identity = row.get('music_identity')
            if row.get('role') != 'music' or not isinstance(identity, dict) or identity.get('version') != 1:
                continue
            path = row.get('library_source') or row.get('path')
            if path and identity.get('head'):
                identities[str(path)] = dict(identity)
        if identities:
            self.last_recordings = tuple(identities.values())

    def for_episode(self, job, previous):
        if self._rows is None:
            positions = {}
            self._rows = _prepare_candidates(job, positions)
            self._positions = positions
        # Scoring only reads candidate rows. An explicit override always has priority,
        # even when the same track also occurs in the directory or in the history.
        rows = self._rows.copy()
        for key in previous:
            index = self._positions.get(key)
            if index is not None:
                rows[index] = dict(rows[index], previous=True)
        return rows


def decode(job, path, rate, channels, seconds, seek=(), trim_silence=True):
    import numpy as np
    filters=(['-af','silenceremove=start_periods=1:start_duration=0.04:start_threshold=-65dB:start_silence=0.06']
             if trim_silence else [])
    cmd=[job['ffmpeg'],'-v','error','-nostdin',*seek,'-i',str(path),'-map','0:a:0',*filters,
         '-t',str(seconds),'-ar',str(rate),'-ac',str(channels),'-f','f32le','pipe:1']
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
    if result.returncode:
        raise ValueError('音频无法解码')
    data=np.frombuffer(result.stdout,np.float32).reshape(-1,channels)
    if len(data)<rate/25 or not np.isfinite(data).all() or np.max(np.abs(data))<.001:
        raise ValueError('音频没有可用电平或时长')
    return data


def fingerprint(wave):
    """A short time/frequency signature permits matching re-encodes without trusting a track title."""
    import numpy as np
    blocks=wave[:len(wave)//512*512].reshape(-1,512)
    bands=abs(np.fft.rfft(blocks*np.hanning(512),axis=1))[:,1:].reshape(-1,128,2).sum(axis=2)
    return np.sqrt(bands).astype('float32')


def similar(left,right,max_shift=2):
    import numpy as np
    if abs(len(left)-len(right))>6 or min(len(left),len(right))<5: return False
    # Average neighbouring time windows to tolerate codec delay and tiny
    # resampling differences without losing the notes or their sequence.
    left=left[:-2]+2*left[1:-1]+left[2:]
    right=right[:-2]+2*right[1:-1]+right[2:]
    for distance in range(min(max_shift,min(len(left),len(right))//4)+1):
        for shift in ((-distance,distance) if distance else (0,)):
            a=left[max(0,shift):]
            b=right[max(0,-shift):]
            n=min(len(a),len(b))
            norm=np.sqrt(np.sum(a[:n]**2)*np.sum(b[:n]**2))
            if norm and np.sum(a[:n]*b[:n])/norm>.988: return True
    return False


def source_duration(job,path):
    ffprobe=job.get('ffprobe') or Path(job['ffmpeg']).with_name('ffprobe.exe')
    duration=None
    try:
        meta=subprocess.run([str(ffprobe),'-v','error','-show_entries','format=duration','-of',
                             'default=nk=1:nw=1',str(path)],capture_output=True,timeout=20)
        duration=float(meta.stdout.strip())
    except (ValueError,OSError,subprocess.TimeoutExpired):
        pass
    return duration


def later_signature(job,path):
    duration=source_duration(job,path)
    if duration and duration>0:
        position=round(duration*.55) if duration>=8 else duration*.55
        seek=('-ss',str(position))
    else:
        seek=('-sseof','-4')
    try:
        signature=fingerprint(decode(job,path,8000,1,4,seek).ravel())
        return signature if len(signature)>=5 else None
    except (ValueError,subprocess.TimeoutExpired):
        return None


def pack_signature(signature):
    import numpy as np
    if signature is None:
        return None
    packed = np.rint(signature * (255 / signature.max())).astype('uint8')
    return base64.b64encode(zlib.compress(packed.tobytes())).decode('ascii')


def unpack_signature(value):
    import numpy as np
    raw = zlib.decompress(base64.b64decode(value, validate=True))
    if not raw or len(raw) > 128 * 125 or len(raw) % 128:
        raise ValueError('配乐音频指纹格式有误')
    return np.frombuffer(raw, np.uint8).astype('float32').reshape(-1,128)


class MusicCatalog:
    """Decode only auditioned tracks. Remember accepted recordings even after their source is moved."""
    def __init__(self, job):
        self.probe = lru_cache(maxsize=128)(lambda path: self.read_signature(job,path,'intro'))
        self.middle = lru_cache(maxsize=128)(lambda path: self.read_signature(job,path,'middle'))
        self.neighbors = []
        self.used = []
        self.blocked_paths = set()
        self.selected = set()
        self.selected_ids = set()
        self.rejected = set()
        self.neighbor_hits = set()
        self.duplicate_hits = set()
        self.unknown_neighbors = []
        self.preferred = []
        self.preferred_paths = set()
        # Batch reuse is a ranking preference. Explicit adjacent_music
        # exclusions below still have their original, stricter semantics.
        self.last_recordings = []
        pool = job.get('_batch_music_pool')
        if job.get('_score_workspace') and not job.get('music_file') and isinstance(pool, BatchMusicPool):
            for identity in pool.last_recordings:
                previous = self.restore({'music_identity': identity})
                if previous is not None:
                    self.last_recordings.append(previous)
        for cue in job.get('adjacent_music', []):
            source = cue.get('library_source') or cue.get('path')
            if source:
                self.blocked_paths.add(Path(source))
            recording = self.restore(cue)
            if recording is not None:
                self.neighbors.append(recording)
            else:
                self.unknown_neighbors.append(str(source or '源文件未知'))

    @staticmethod
    def read_signature(job,path,part):
        from local_evidence import asset_identity,cache_path,cached_json,save
        version=[asset_identity(path),asset_identity(job['ffmpeg']),part]
        cache=cache_path(job,'music-signatures-v1',version)
        saved=cached_json(cache)
        if isinstance(saved,dict) and 'signature' in saved:
            try:
                # Only a later window may legitimately be silent. A missing
                # intro would break duplicate checks or approve an unknown song.
                if part=='middle' and saved['signature'] is None:
                    return None
                signature=unpack_signature(saved['signature'])
                if len(signature)>=5 and signature.any():
                    if part=='middle':
                        return signature
                    if type(saved.get('energy')) in (int,float) and 0<=saved['energy']<=1:
                        return signature,saved['energy']
            except (KeyError,TypeError,ValueError,zlib.error):
                pass
        if part=='intro':
            signature,energy=probe_music(job,path)
        else:
            signature,energy=later_signature(job,path),None
        if asset_identity(path)!=version[0]:
            raise ValueError('音乐指纹读取期间原片发生变化')
        if cache:
            save(cache,dict(signature=pack_signature(signature),energy=energy))
        return (signature,energy) if part=='intro' else signature

    def restore(self,cue):
        identity = cue.get('music_identity')
        try:
            if isinstance(identity,dict) and identity.get('version') == 1:
                head = unpack_signature(identity['head'])
                middle = unpack_signature(identity['middle']) if identity.get('middle') else None
                return head,middle
        except (KeyError, TypeError, ValueError, zlib.error):
            pass
        # Older projects only recorded a library path.
        source = cue.get('library_source') or cue.get('path')
        if source and self.read(Path(source)) is not None:
            return self.recording(Path(source))
        return None

    def consider_nearby(self,cues):
        for cue in cues:
            source = cue.get('library_source') or cue.get('path')
            if source:
                self.preferred_paths.add(Path(source))
            recording = self.restore(cue)
            if recording is not None:
                self.preferred.append(recording)

    def fits_nearby(self,path):
        return path in self.preferred_paths or (self.preferred and self.read(path) is not None
                                                and self.matches(path,self.preferred))

    def read(self,path):
        if path in self.rejected:
            return None
        try:
            return self.probe(path)
        except (OSError,ValueError,subprocess.TimeoutExpired):
            self.rejected.add(path)
            return None

    def recording(self,path):
        return self.probe(path)[0], self.middle(path)

    def matches(self,path,recordings):
        head = self.probe(path)[0]
        for prior_head,prior_middle in recordings:
            if similar(head,prior_head):
                middle = self.middle(path)
                # A silent middle cannot distinguish two recordings with the same intro.
                if middle is None or prior_middle is None or similar(middle,prior_middle,max_shift=16):
                    return True
        return False

    def eligible(self,path):
        if path in self.blocked_paths:
            self.neighbor_hits.add(path)
            return False
        if path in self.neighbor_hits or path in self.selected or path in self.duplicate_hits or self.read(path) is None:
            return False
        if self.matches(path,self.neighbors):
            self.neighbor_hits.add(path)
            return False
        if self.matches(path,self.used):
            self.duplicate_hits.add(path)
            return False
        return True

    def unavailable(self):
        return self.selected | self.rejected | self.blocked_paths | self.neighbor_hits | self.duplicate_hits

    def select(self,path):
        head,middle = self.recording(path)
        self.selected.add(path)
        self.used.append((head,middle))
        return dict(version=1,head=pack_signature(head),middle=pack_signature(middle))

    def has_distinct(self,pool,count):
        available = list(self.used)
        for row in pool:
            path = row['path']
            if path in self.selected or self.read(path) is None or self.matches(path,available):
                continue
            available.append(self.recording(path))
            if len(available) >= count:
                return True
        return False


def probe_music(job, path):
    import numpy as np
    wave=decode(job,path,8000,1,8).ravel()
    windows=wave[:len(wave)//160*160].reshape(-1,160)
    envelope=np.sqrt(np.mean(windows**2,axis=1))
    audible=np.flatnonzero(envelope>max(.0006,float(envelope.max())*.012))
    if len(audible)<30 or audible[-1]-audible[0]<50:
        raise ValueError('仅检测到瞬态或极短声响')
    motion=float(np.mean(np.abs(np.diff(envelope))))/(float(np.mean(envelope))+1e-7) if len(envelope)>1 else 0.
    high=float(np.sqrt(np.mean(np.diff(wave)**2)))/(float(np.sqrt(np.mean(wave**2)))+1e-7)
    return fingerprint(wave),min(1.,motion*1.6+high*.6)


def fill_closing_music(data, duration):
    """Keep the chosen passage and crossfade into the same music if it runs short."""
    import numpy as np

    samples_per_frame = 1920
    count = min(duration, len(data)//samples_per_frame)
    data = data[:count*samples_per_frame]
    peaks = np.max(np.abs(data.reshape(count,samples_per_frame,2)),axis=(1,2))
    active = np.flatnonzero(peaks > max(.001, float(peaks.max())*.004))
    if len(active) and count-active[-1]-1 >= 5:
        count = int(active[-1])+1
        data = data[:count*samples_per_frame]
    if count == duration:
        return data,count

    size = duration*samples_per_frame
    result = np.empty((size,2),dtype=data.dtype)
    filled = len(data)
    result[:filled] = data
    passage = data[-4*48000:]
    overlap = min(4800,len(passage)//4)
    ramp = np.linspace(0,1,overlap,dtype=data.dtype)[:,None]
    while filled < size:
        result[filled-overlap:filled] *= 1-ramp
        result[filled-overlap:filled] += passage[:overlap]*ramp
        length = min(size-filled,len(passage)-overlap)
        result[filled:filled+length] = passage[overlap:overlap+length]
        filled += length
    return result,count


def write_cue(job, path, target, at, duration, activity=None, source_start=0., masking=0.,
              original=None,level_receipt=None,*,fade_in_s=.28,fade_out_s=.48,require_full=False,closing=False,
              native=False,phrase_frames=None,bpm=None):
    import numpy as np
    import soundfile as sf
    from local_evidence import asset_identity,cache_path,cached_json,save
    from music_gain import (MUSIC_ACTIVE_PEAK_DBFS,MUSIC_METER_PEAK_DBTP,finalize_metered_music,measure_audio)
    source_id=asset_identity(path)
    identity=[source_id,asset_identity(job['ffmpeg']),duration,source_start,MUSIC_ACTIVE_PEAK_DBFS,MUSIC_METER_PEAK_DBTP,
              fade_in_s,fade_out_s,require_full]
    if closing:
        identity.append('closing_music')
    if native:
        identity.extend(('native_fades',phrase_frames,bpm))
    cache=cache_path(job,'music-stems-native-v3' if native else 'music-stems-meter-v2',identity)
    wave=cache.with_suffix('.wav') if cache else None
    saved=cached_json(cache)
    if isinstance(saved,dict) and wave.is_file():
        with wave.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest==saved.get('wav_sha256'):
            shutil.copyfile(wave,target)
            if level_receipt is not None:
                level_receipt.update(saved['level'])
            return saved['frames']
    # Keep the measured source offset exact; removing silence here would silently
    # change the excerpt chosen during acoustic analysis.
    requested = min(duration,phrase_frames) if native and phrase_frames else duration
    data=decode(job,path,48000,2,requested/25,seek=('-ss',str(source_start)),trim_silence=False)
    frames=min(duration,len(data)//1920)
    if frames<1:
        raise ValueError('音乐段不足一帧')
    if native:
        from music_passage import audible_passage,extend_passage
        if frames < requested:
            raise ValueError('所选音乐源乐句短于实际需要')
        data=data[:requested*1920]
        audible_passage(data)
        data,loop=extend_passage(data,duration,bpm)
        continuity=audible_passage(data)
        frames=duration
    elif closing:
        data,source_frames=fill_closing_music(data,duration)
        frames=duration
    if require_full and frames!=duration:
        raise ValueError('所选音乐源区间短于计划配乐段')
    data=data[:frames*1920].copy()
    if not native:
        for edge, seconds in ((data,fade_in_s),(data[::-1],fade_out_s)):
            length=min(len(data)//3,round(48000*seconds))
            if length: edge[:length]*=np.linspace(0,1,length)[:,None]
    data,receipt=finalize_metered_music(data,ffmpeg=job['ffmpeg'],fade_in_s=0. if native else fade_in_s,
                                        fade_out_s=0. if native else fade_out_s)
    if native:
        receipt.update(fades_baked=False,source_continuity=continuity,source_passage_frames=requested,
                       contiguous_source_frames=loop['exit_frame'] if loop else frames,
                       repeated_music_frames=frames-loop['exit_frame'] if loop else 0,phrase_join=loop)
    elif closing:
        receipt['contiguous_source_frames']=source_frames
        receipt['repeated_music_frames']=frames-source_frames
    sf.write(target,data,48000,subtype='PCM_24')
    readback,rate=sf.read(target,dtype='float64',always_2d=True)
    if rate!=48000 or len(readback)!=frames*1920:
        raise ValueError('预生成配乐WAV读回时长或采样率不符')
    receipt['wav_readback']=measure_audio(readback,ffmpeg=job['ffmpeg'])
    if native:
        receipt['wav_continuity']=audible_passage(readback)
    if receipt['wav_readback']['true_peak_dbtp'] is not None and receipt['wav_readback']['true_peak_dbtp']>MUSIC_METER_PEAK_DBTP:
        raise ValueError(f'预生成配乐WAV读回真峰超过 {MUSIC_METER_PEAK_DBTP:g} dBTP')
    if cache:
        if asset_identity(path)!=source_id:
            raise ValueError('配乐导出期间原文件发生变化')
        staging=wave.with_name(f'.{wave.name}.{uuid.uuid4().hex}.tmp')
        try:
            shutil.copyfile(target,staging)
            with staging.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            staging.replace(wave)
            save(cache,dict(wav_sha256=digest,frames=frames,level=receipt))
        finally:
            staging.unlink(missing_ok=True)
    if level_receipt is not None:
        level_receipt.update(receipt)
    return frames


def extend_closing_cue(job,work,cue,output,story_frames,sections):
    from audio_track_contract import TAIL_FREEZE_FRAMES
    from music_arrangement import FPS

    start = round(cue['start_s']*FPS)
    previous_end = round(cue['end_s']*FPS)
    end = story_frames+TAIL_FREEZE_FRAMES
    length = end-start
    fade_frames = min(18,length//3)
    fade_out = fade_frames/FPS
    level = {}
    target = Path(output['path'])
    staging = work/f'.片尾配乐_{uuid.uuid4().hex}.wav'
    try:
        write_cue(job,Path(cue['library_source']),staging,start,length,source_start=cue['library_source_in_s'],
                  level_receipt=level,fade_in_s=cue['fade_in_s'],fade_out_s=fade_out,require_full=True,closing=True)
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    following = [index for index,section in enumerate(sections) if section['start_frame']>=previous_end]
    cue.update(end_s=end/FPS,fade_out_s=fade_out,normalization=level,
               section_indexes=cue['section_indexes']+following,
               library_source_out_s=round(cue['library_source_in_s']+level['contiguous_source_frames']/FPS,5),
               closing_fade=dict(start_frame=end-fade_frames,end_frame=end))
    output.update(cue,source_out_s=length/FPS)
    return previous_end,following


def _try_stem(job,work,window,row,match,target,voice_trials):
    from music_arrangement import FPS
    from music_vocal import vocal_profile
    from music_match import dialogue_weight

    duration = window['render_end']-window['render_start']
    passage = match.get('source_passage_frames',duration)
    offsets = [match['start_s'],*(a['start_s'] for a in match.get('alternatives',()) if a['appropriate'])]
    failures = []
    for offset in dict.fromkeys(offsets):
        if job.get('_cancel_file'):
            from native.state import check_cancel
            check_cancel(job,work)
        voice = vocal_profile(job,row['path'],offset,passage/FPS,work)
        voice_trials.append(dict(path=str(row['path']),start_s=offset,**voice))
        if voice['prominent'] and (dialogue_weight(window)>=.12 or not row['explicit']):
            failures.append('拟用乐段的人声突出')
            continue
        level = {}
        staging = Path(target).with_name(f'.选段_{uuid.uuid4().hex}.wav')
        try:
            selected = dict(match,start_s=offset,vocal_profile=voice)
            if offset!=match['start_s']:
                from music_match import measure_excerpt
                measured = measure_excerpt(job,row['path'],offset,passage/FPS,work,section=window)
                # The replacement passage may start on a very different
                # texture. Its receipt must follow the verified source trim.
                selected['section_shape']=measured.pop('section_shape',[])
                selected.update(features=measured,bpm=measured['bpm'],bpm_confidence=measured['bpm_confidence'],
                                bpm_status=measured['bpm_status'],verified_alternate=True,
                                prior_excerpt_failures=list(failures))
            if job.get('_music_originals'):
                from original_score import verify_passage
                level=verify_passage(job,row['path'],offset,min(passage,duration),duration,selected.get('bpm'),decode)
            else:
                write_cue(job,row['path'],staging,window['render_start'],duration,source_start=offset,
                          level_receipt=level,native=True,phrase_frames=match.get('source_passage_frames'),
                          bpm=selected.get('bpm'),fade_in_s=0.,fade_out_s=0.,require_full=True)
                staging.replace(target)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            failures.append(str(exc)[:160])
            continue
        finally:
            staging.unlink(missing_ok=True)
        return dict(window=window,render_start=window['render_start'],render_end=window['render_end'],
                    start=window['start_frame'],end=window['end_frame'],row=row,match=selected,
                    target=target,level=level)
    raise ValueError('；'.join(dict.fromkeys(failures)) or '选段未生成可听配乐')


def _tested_sources(window,auditions):
    frames=[window['start_frame'],window['end_frame']]
    return {Path(c['path']) for a in auditions if a.get('record_frames')==frames
            for c in a.get('candidates',())}


def _within_limit(job,window,auditions,path):
    from music_audition import limits
    mode,(_,cap)=limits(job,window['kind'])
    checked=_tested_sources(window,auditions)
    return mode=='legacy' or path in checked or len(checked)<cap


def _choose_stem(job,work,window,order,catalog,number,label,auditions):
    from music_arrangement import asset_filename,evaluate
    from music_audition import limits,weak_reason
    from music_match import dialogue_weight,match_excerpt,match_phrase

    mode,(first,cap) = limits(job,window['kind'])
    dialogue = dialogue_weight(window)
    rescue = bool(window.get('requested_kind'))
    adaptive = mode!='legacy'
    tried,phrase_pool = set(),{}
    trials,voices,eligible = [],[],[]
    render_span = dict(window,start_frame=window['render_start'],end_frame=window['render_end'])
    receipt = dict(record_frames=[window['start_frame'],window['end_frame']],render_frames=[
        window['render_start'],window['render_end']],kind=window['kind'],candidates=trials,vocal_candidates=voices,
        requested_kind=window.get('requested_kind',window['kind']),hard_boundary=bool(window.get('hard_boundary')),
        change_reason=window.get('change_reason',window.get('reason','')),analysis_mode=mode,
        first_batch=8 if rescue else first,recording_limit=cap,batches=[])
    # Fallbacks and alternate allocations share the original limit. Leave
    # one slot for checking the established source if all new songs fail.
    known = _tested_sources(window,auditions) if adaptive else set()
    if (adaptive and not known and not rescue and window.get('prefer_distinct')
            and catalog.selected and job.get('_music_originals')):
        cap-=1
    auditions.append(receipt)

    def audition(rows,matcher,*,defer_weak=False):
        judged = evaluate(job,work,render_span,rows,matcher) if rows else []
        if rows:
            receipt['batches'].append(dict(method='excerpt' if matcher is match_excerpt else 'phrase',count=len(rows),
                                           appropriate=sum(bool(m.get('appropriate')) for _,m in judged)))
        for row,match in judged:
            trial = dict(path=str(row['path']),**match)
            trials.append(trial)
            if match.get('unreadable'):
                catalog.rejected.add(row['path'])
            if match.get('can_join_phrase'):
                phrase_pool[row['path']] = row
            if match.get('appropriate'):
                eligible.append((row,match,trial))
        reuse_cost = .08 if job.get('_score_workspace') else .035
        def rank(item):
            row,match,trial=item
            # A title nominates a recording, but should not pay for an
            # excessively busy excerpt under dialogue. Keep the raw scores.
            cost=match['score']
            colour=max(0.,match.get('metadata_fit',0.))
            distance=max(0.,match.get('acoustic_score',0.))
            speech=max(0.,match.get('speech_masking_proxy',0.)-.19)
            cost+=colour*min(.135,distance*.85)+dialogue*speech*.36
            cost+=reuse_cost if row['previous'] or trial.get('previous_recording') else 0
            cost-=.07 if row['explicit'] else 0
            trial['selection_cost']=round(cost,6)
            return cost,row.get('recording_id') or str(row['path'])
        eligible.sort(key=rank,reverse=True)
        while eligible:
            # Keep this valid choice in contention. Compare both rounds before
            # running expensive vocal or source verification on a weak winner.
            row,match,trial = eligible[-1]
            if defer_weak and not row['explicit'] and (reason:=weak_reason(match)):
                receipt['expand_reason'] = reason
                break
            eligible.pop()
            path = row['path']
            target = work/asset_filename(number,label,path)
            try:
                if row.get('recording_id') in catalog.selected_ids or not catalog.eligible(path):
                    trial['rejection'] = '已用录音、邻集录音或无法核验音频指纹'
                    continue
                # Check only finalists. A different encoding of the previous
                # timeline's song gets the same penalty as an identical path.
                # It remains selectable if it still fits this scene best.
                if (not row['previous'] and not row['explicit'] and not trial.get('previous_recording')
                        and getattr(catalog,'last_recordings',()) and catalog.matches(path,catalog.last_recordings)):
                    trial['previous_recording']=True
                    eligible.append((row,match,trial))
                    eligible.sort(key=rank,reverse=True)
                    continue
                catalog.recording(path)
                stem = _try_stem(job,work,window,row,match,target,voices)
                stem['identity'] = catalog.select(path)
                if row.get('recording_id'):
                    catalog.selected_ids.add(row['recording_id'])
                receipt['selected_source'] = str(path)
                return stem
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                trial['rejection'] = str(exc)[:240]
                if '静音' in str(exc) or '短于' in str(exc):
                    phrase_pool[path] = row
        return None

    budgets=(8,) if rescue else (first,cap-first)
    for index,budget in enumerate(budgets):
        blocked=tried | catalog.unavailable()
        if adaptive and index:
            # Recompute folder/style quotas at the target breadth. A second
            # copy of the small quota can miss an entire musical palette.
            wider=order.shortlist(cap,catalog.unavailable(),diversify=True)
            rows=[r for r in wider if r['path'] not in tried][:budget]
        else:
            rows=order.shortlist(budget,blocked,diversify=adaptive)
        checked=known | tried
        if known and len(checked)+len(rows)>cap:
            extra=[r['path'] for r in rows if r['path'] not in checked][:max(0,cap-len(checked))]
            rows=order.shortlist(budget,blocked,diversify=True,allowed=known.union(extra))
        if index and rows:
            receipt.setdefault('expand_reason','首批没有通过声学、人声和录音核对的可用乐段')
        elif index:
            receipt.pop('expand_reason',None)
        if rows:
            tried.update(r['path'] for r in rows)
        receipt['recordings_checked']=len(known | tried)
        selected = audition(rows,match_excerpt,defer_weak=adaptive and not rescue and index==0 and len(rows)==first)
        if selected:
            return selected
        if len(rows)<budget:
            break
    if phrase_pool:
        return audition(list(phrase_pool.values()),match_phrase)
    return None


def _trim_blocked_ends(window,blocked):
    from music_arrangement import uncovered_intervals
    spans = list(uncovered_intervals(window['render_start'],window['render_end'],blocked))
    if not spans:
        return window
    left,right = spans[0][0],spans[-1][1]
    origin = window['render_start']
    if origin==left and window['render_end']==right:
        return window
    shape = []
    for row in window['section_shape']:
        a = max(left,origin+row['start_offset_frame'])
        b = min(right,origin+row['end_offset_frame'])
        if b>a:
            shape.append(dict(row,start_offset_frame=a-left,end_offset_frame=b-left))
    return dict(window,render_start=left,render_end=right,section_shape=shape)


def _continue_at_turn(job,work,windows,stems,index,labels,attempts,blocked,notes):
    """Check one adjacent recording only. It must still pass voice and source verification."""
    from music_arrangement import FPS,asset_filename
    from music_match import match_continuation
    from music_turn import separate_reason,turn_context

    incoming=windows[index]
    previous=stems[index-1] if index else None
    if not previous or incoming.get('narrative_boundary') not in ('scene','time','turn'):
        return None
    row=previous['row']
    at=incoming['start_frame']
    note=dict(record_frames=[at,incoming['end_frame']],source=str(row['path']),
              boundary=incoming['narrative_boundary'],previous_kind=previous['window']['kind'],
              requested_kind=incoming['kind'],same_recording=False)
    notes.append(note)
    reason=separate_reason(previous['window'],incoming)
    if not reason and (previous['end']!=at or any(a<at+1 and b>at-1 for a,b in blocked)):
        reason='分界处有原声保留或停乐，分别核对两侧音乐'
    if (not reason and index>1 and not stems[index-2] and not previous['window'].get('hard_boundary')
            and windows[index-2]['end_frame']==previous['start']):
        reason='前一段可能需要向前补足，暂不依赖尚未确定的原曲接点'
    if not reason and (previous['level'].get('phrase_join') or previous['window'].get('requested_kind')):
        reason='前段使用循环或替代曲目，重新核对新段的叙事和曲目'
    if reason:
        note['reason']=reason
        return None
    seconds=(incoming['render_end']-incoming['render_start'])/FPS
    voices=[]
    path=row['path']
    if not _within_limit(job,incoming,attempts,path):
        note['reason']='本段候选已达上限，不再追加原曲选段'
        return None
    try:
        context=turn_context(previous,incoming,stems)
        match=match_continuation(job,path,seconds,incoming,work,description=row['description'],turn=context)
        if not match.get('appropriate'):
            note['reason']=match['reason']
            return None
        target=work/asset_filename(index+1,labels[incoming['kind']],path)
        stem=_try_stem(job,work,incoming,row,match,target,voices)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        note['reason']=str(exc)[:200]
        return None
    proof=match['same_recording']
    why={'continuous_source':'原曲后续乐段贴合新情绪，沿用连续的原声区间',
         'pulse_aligned':'改接原曲未用乐段，实测脉冲速度和相位相符',
         'quiet_crossfade':'原曲未用乐段的音色和电平相近，采用交叉淡化'}[proof['method']]
    note.update(same_recording=True,reason=why,handoff=proof)
    stem.update(identity=previous['identity'],continued=True)
    attempts.append(dict(record_frames=note['record_frames'],render_frames=[stem['render_start'],stem['render_end']],
                         kind=incoming['kind'],selected_source=str(path),same_recording=True,reason=why,
                         candidates=[dict(path=str(path),**match)],vocal_candidates=voices))
    return stem


def _pick_windows(job,work,windows,pool,catalog,labels,attempts,blocked,notes):
    """Reserve a recording per required scene before filling optional entrances."""
    from music_arrangement import AuditionOrder,uncovered_intervals
    from music_match import RELATED,metadata_fit

    stems=[None]*len(windows)
    if not pool:
        return stems

    # Scope all rankings to this fixed pool and episode. A changed history in
    # the next episode must get its own priorities and deterministic tie order.
    # Integer intensity levels and fractional strengths have different scales.
    @lru_cache(maxsize=8,typed=True)
    def fallback_pool(kind,intensity):
        compatible,beds=[],[]
        for row in pool:
            title=row['description']
            if metadata_fit(title,kind,intensity=intensity)>=0:
                compatible.append(row)
            elif metadata_fit(title,'neutral',intensity=1)>=.86:
                beds.append(row)
        return compatible,compatible+beds

    @lru_cache(maxsize=12,typed=True)
    def ranking(kind,intensity,requested=None,requested_intensity=None):
        choices=pool
        if requested is not None:
            compatible,with_beds=fallback_pool(requested,requested_intensity)
            choices=with_beds if kind=='neutral' else compatible
        seed=job.get('_score_audition_key') or job.get('episode')
        return AuditionOrder(choices,kind,seed,partial(metadata_fit,intensity=intensity))

    leads,optional=[],[]
    needs_lead=True
    for i,w in enumerate(windows):
        needs_lead=needs_lead or w.get('hard_boundary',False)
        if not any(uncovered_intervals(w['start_frame'],w['end_frame'],blocked)):
            continue
        (leads if needs_lead else optional).append(i)
        needs_lead=False

    pending=[]
    for indexes in (leads,optional):
        # Do not spend the only compatible song of a later scene on an
        # earlier fallback. Every pass shares the same fingerprint catalog.
        for i in indexes:
            w=windows[i]
            independent=bool(w.get('prefer_distinct')) and not job.get('_single_requested_music')
            if i and stems[i-1] is None and w.get('narrative_boundary') in ('turn','scene') and not independent:
                pending.append(i)
            stem=None if independent else _continue_at_turn(job,work,windows,stems,i,labels,attempts,blocked,notes)
            if stem:
                stems[i]=stem
                continue
            order=ranking(w['kind'],w.get('intensity'))
            stems[i]=_choose_stem(job,work,w,order,catalog,i+1,labels[w['kind']],attempts)
        # With a sparse library, the song chosen for the opening may be
        # the *only* one that works later. Try the reverse assignment before
        # falling back to a weaker mood or another section of the first track.
        if job.get('_music_originals') and len(leads)+len(optional)==2 and len(pool)>1:
            active=sorted([*leads,*optional])
            if (active[1] in indexes and windows[active[1]].get('prefer_distinct')
                    and sum(stems[i] is not None for i in active)==1):
                _try_reassignment(job,work,windows,stems,active,catalog,ranking,labels,attempts,notes)
        for i in indexes:
            if stems[i]:
                continue
            w=windows[i]
            kind=w['kind']
            if i>=2 and stems[i-1] and job.get('_music_originals'):
                stems[i]=_return_theme(job,work,windows,stems,i,labels,blocked,attempts,notes)
                if stems[i]:
                    continue
            if w.get('prefer_distinct'):
                # This does not override a time reset, blocked source or an
                # incompatible new dramatic role. All voice checks still run.
                stems[i]=_continue_at_turn(job,work,windows,stems,i,labels,attempts,blocked,notes)
                if stems[i]:
                    continue
            related=('argument','menace') if kind=='conflict' else RELATED.get(kind,())
            options=[k for k in related if k in labels and k!='neutral']
            if kind!='neutral':
                options.append('neutral')
            # A warm or playful title can be a match for some quiet scenes.
            # Do not reclassify it as generic underscore in a confrontation.
            unavailable=catalog.unavailable()
            if not options:
                continue
            compatible,with_beds=fallback_pool(kind,w['intensity'])
            for alternate in options:
                # A more permissive neighboring mood must not make an explicitly
                # incompatible track eligible. Neutral beds get their own audition.
                choices=with_beds if alternate=='neutral' else compatible
                if not any(row['path'] not in unavailable for row in choices):
                    continue
                why=f'{labels[kind]}没有合适的新录音，本段改用{labels[alternate]}'
                local=dict(w,kind=alternate,requested_kind=kind,reason=why)
                if alternate=='neutral':
                    local.update(intensity=1,arc='steady')
                order=ranking(alternate,local['intensity'],kind,w['intensity'])
                stem=_choose_stem(job,work,local,order,catalog,i+1,labels[alternate],attempts)
                if stem:
                    stems[i]=stem
                    notes.append(dict(record_frames=[w['start_frame'],w['end_frame']],
                                      source=str(stem['row']['path']),requested_kind=kind,
                                      selected_kind=alternate,reason=why))
                    break
    # A preceding optional cue can only be known after the required entrances
    # have reserved their songs. Revisit it before committing the actual edit.
    for i in pending:
        if stems[i] and stems[i].get('theme_reserved'):
            continue  # Its source offset is part of a later theme's proof.
        if i+1<len(stems) and stems[i+1] and stems[i+1].get('continued'):
            continue  # Do not invalidate the already verified next source seam.
        prior=stems[i]
        stem=_continue_at_turn(job,work,windows,stems,i,labels,attempts,blocked,notes)
        if stem:
            stems[i]=stem
            if prior:
                for trial in attempts:
                    if (trial.get('record_frames')==[prior['start'],prior['end']]
                            and trial.get('selected_source')==str(prior['row']['path'])):
                        trial['reservation_released']=True
    return stems


def _return_theme(job,work,windows,stems,index,labels,blocked,attempts,notes):
    """Only after independent auditions fail, allow a nonadjacent theme to return."""
    from music_arrangement import FPS,asset_filename,uncovered_intervals
    from music_match import match_reprise

    w=windows[index]
    previous=stems[index-1]
    if not w.get('hard_boundary') or w['end_frame']-w['start_frame']<4*FPS:
        return
    # An interposed stem completely swallowed by a retained recording cannot
    # establish a different song. Don't count repeated clips of that stem.
    if not any(b-a>=8*FPS for a,b in uncovered_intervals(previous['start'],previous['end'],blocked)):
        return
    adjacent={previous['row']['path']}
    following=next((s for s in stems[index+1:] if s),None)
    if following:
        adjacent.add(following['row']['path'])
    prior=next((s for s in reversed(stems[:index-1]) if s and s['row']['path'] not in adjacent
                and s['window']['kind']==w['kind'] and not s['window'].get('requested_kind')),None)
    if not prior:
        return
    row=prior['row']
    path=row['path']
    if not _within_limit(job,w,attempts,path):
        return
    used=[(s['match']['start_s'],s['match']['start_s']+s['level']['source_passage_frames']/FPS)
          for s in stems if s and s['row']['path']==path]
    seconds=(w['render_end']-w['render_start'])/FPS
    receipt=dict(record_frames=[w['start_frame'],w['end_frame']],kind=w['kind'],reprise=True,
                 candidates=[],vocal_candidates=[])
    attempts.append(receipt)
    try:
        match=match_reprise(job,path,seconds,w,work,description=row['description'],used=used)
        trial=dict(match,path=str(path))
        receipt['candidates'].append(trial)
        if not match.get('appropriate'):
            return
        target=work/asset_filename(index+1,labels[w['kind']],path)
        stem=_try_stem(job,work,w,row,match,target,receipt['vocal_candidates'])
        start=stem['match']['start_s']
        if any(start<hi and start+seconds>lo for lo,hi in used):
            trial['rejection']='回归原曲不能重复已用的源音乐范围'
            return
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        receipt['reason']=str(exc)[:180]
        return
    stem['identity']=prior['identity']
    stem['match']['reprise']=True
    for selected in stems:
        if selected and selected['row']['path']==path:
            selected['theme_reserved']=True
    receipt['selected_source']=str(path)
    notes.append(dict(record_frames=receipt['record_frames'],source=str(path),
                      reason='中间已有独立配乐，当前段回到前一主题，另选未使用且已核验的原曲乐句'))
    return stem


def _try_reassignment(job,work,windows,stems,active,catalog,ranking,labels,attempts,notes):
    """Try both directions of one two-cue conflict. Commit the pair atomically."""
    from music_arrangement import AuditionOrder
    from music_match import metadata_fit

    taken,empty=sorted(active,key=lambda i:stems[i] is None)
    original=stems[taken]
    row=original['row']
    first,second=windows[taken],windows[empty]
    if row['explicit'] or original.get('continued') or first.get('requested_kind'):
        return
    alternate=ranking(first['kind'],first.get('intensity'))
    if not alternate.shortlist(1,catalog.unavailable()):
        return
    if (metadata_fit(row['description'],second['kind'],intensity=second['intensity'])<0
            or not _within_limit(job,second,attempts,row['path'])):
        return
    only=AuditionOrder([row],second['kind'],None,partial(metadata_fit,intensity=second['intensity']))
    newcomer=MusicCatalog(job)
    reserved=_choose_stem(job,work,second,only,newcomer,empty+1,labels[second['kind']],attempts)
    if not reserved:
        return
    receipt=attempts[-1]
    replacement=_choose_stem(job,work,first,alternate,catalog,taken+1,labels[first['kind']],attempts)
    if not replacement:
        receipt['reservation_released']=True
        return
    stems[empty],stems[taken]=reserved,replacement
    for record in attempts:
        if (record.get('selected_source')==str(row['path'])
                and record.get('record_frames')==[first['start_frame'],first['end_frame']]):
            record['reservation_released']=True
    notes.append(dict(record_frames=[second['start_frame'],second['end_frame']],
                      reason='首选录音更难替代，交换候选后两个段落均通过独立选段与人声检查'))


def _extend_available(job,work,windows,stems,auditions,blocked):
    """Never extend in either direction through a required change of music."""
    splits=[i for i,w in enumerate(windows) if i and w.get('hard_boundary')]
    if job.get('_single_requested_music'):
        splits=[]
    result=[]
    for a,b in zip([0,*splits],[*splits,len(windows)]):
        result.extend(_extend_region(job,work,windows[a:b],stems[a:b],auditions,blocked))
    return result


def _extend_region(job,work,windows,stems,auditions,blocked):
    """Only optional entrances within this one region may be absorbed."""
    from music_arrangement import FPS
    from music_match import match_excerpt

    owners = [i for i,stem in enumerate(stems) if stem]
    if not owners:
        return []
    first = 0
    for pos,i in enumerate(owners):
        stem = stems[i]
        stop = owners[pos+1] if pos+1<len(owners) else len(windows)
        if first<i or stop>i+1:
            left,right = windows[first],windows[stop-1]
            window = dict(stem['window'],start_frame=left['start_frame'],end_frame=right['end_frame'],
                          render_start=left['render_start'],render_end=right['render_end'],section_shape=[])
            if first<i:
                window.update(hard_boundary=bool(left.get('hard_boundary')),
                              change_reason=left.get('change_reason') or left.get('reason',''))
            window = _trim_blocked_ends(window,blocked)
            if window['render_start']==stem['render_start'] and window['render_end']==stem['render_end']:
                stem.update(start=window['start_frame'],end=window['end_frame'],window=window)
                first = stop
                continue
            row = stem['row']
            seconds = (window['render_end']-window['render_start'])/FPS
            diagnostics = []
            voices = []
            receipt = dict(record_frames=[window['start_frame'],window['end_frame']],continued=str(row['path']),
                           continued_successfully=False,
                           reason=('只指定了一首原曲，按同一首的实测乐句连续铺设' if job.get('_single_requested_music')
                                   else '同一剧情段缺少合适的新曲，延续已实测的同一首音乐'),
                           vocal_candidates=voices,diagnostics=diagnostics)
            auditions.append(receipt)
            prior = stem['match']
            # A second unconstrained search could silently replace an already
            # verified same-song join with a different source offset.
            locked=bool(prior.get('same_recording') or prior.get('reprise') or stem.get('theme_reserved'))
            match=None if locked else match_excerpt(job,row['path'],seconds,window,work,description=row['description'])
            count = stem['level']['source_passage_frames']
            repeat = dict(prior,mode='measured_phrase',source_passage_frames=count,duration_s=seconds,
                          alternatives=[],reason=receipt['reason'])
            staging = work/f'.续乐_{uuid.uuid4().hex}.wav'
            try:
                for candidate in (repeat,) if locked else (match,repeat):
                    if not candidate.get('appropriate'):
                        diagnostics.append(candidate['reason'])
                        continue
                    try:
                        extended = _try_stem(job,work,window,row,candidate,staging,voices)
                    except (OSError,ValueError,subprocess.SubprocessError) as exc:
                        diagnostics.append(str(exc)[:180])
                        continue
                    if not job.get('_music_originals'):
                        staging.replace(stem['target'])
                    extended.update(target=stem['target'],identity=stem['identity'],continued=True)
                    stems[i] = extended
                    receipt['continued_successfully'] = True
                    break
            finally:
                staging.unlink(missing_ok=True)
        first = stop
    return [stems[i] for i in owners]


def _source_frame(level,offset):
    loop = level.get('phrase_join')
    if loop and offset>=loop['exit_frame']:
        return loop['start_frame']+(offset-loop['exit_frame'])%loop['period_frames']
    return offset


def _timeline_music(job,work,stems,sections,labels,narrative,blocked,end,*,originals=False,notes=None):
    from music_arrangement import FPS,CROSSFADE_FRAMES,CLOSING_FADE_FRAMES,uncovered_intervals
    from music_features import analyze
    from music_match import dialogue_weight
    from music_passage import measured_accent,overlap_meter
    from music_turn import aligned_overlap
    from original_score import calibrate,clear_handoff,clip_rows,source_passages

    cues,outputs,transitions = [],[],[]
    story_end=min(end,sections[-1]['end_frame']) if sections else end
    markers = {row['frame']:row for row in narrative.get('beat_cut_candidates',[])}
    # Unfilled hard windows are real gaps. Fade at both edges just like a
    # retained source passage, without counting them as intended silence.
    gaps=list(uncovered_intervals(0,end,[(s['start'],s['end']) for s in stems]))
    for run_start,run_end in uncovered_intervals(0,end,[*blocked,*gaps]):
        # One isolated closing frame has no room for both audible music and
        # a real tail fade. Leave it uncovered and account for it in the plan.
        if run_end==end and run_end-run_start==1:
            if notes is not None:
                notes.append(dict(record_frames=[run_start,run_end],unscored=True,
                                  reason='末尾只余一帧，无法兼顾原曲和尾淡，保留空隙'))
            continue
        pieces = [dict(stem=stem,a=max(run_start,stem['start']),b=min(run_end,stem['end']))
                  for stem in stems if stem['start']<run_end and stem['end']>run_start]
        # Two bodies, one overlap, plus any preceding overlap and tail fade.
        # If they cannot fit, use a single available handle on this tiny island.
        for i in range(len(pieces)-2,-1,-1):
            left,right = pieces[i:i+2]
            required=3+int(i>0)+int(right['b']==end)
            if left['b']!=right['a'] or right['b']-left['a']>=required:
                continue
            first,anchor,stop=left['a'],right['a'],right['b']
            if ((right['stem']['window'].get('hard_boundary') or right['a'] in markers)
                    and right['stem']['render_start']<=left['a']):
                # Prefer the incoming track at a required change.
                right['a'] = left['a']
                pieces.pop(i)
            elif left['stem']['render_end']>=right['b']:
                left['b'] = right['b']
                pieces.pop(i+1)
            elif right['stem']['render_start']<=left['a']:
                right['a'] = left['a']
                pieces.pop(i)
            else:
                continue
            if notes is not None:
                notes.append(dict(record_frames=[first,stop],dramatic_frame=anchor,
                                  source=str(pieces[i]['stem']['row']['path']),
                                  reason='极短区间不足以容纳两首原曲及交叉，使用一段已实测的原曲'))
        for piece in pieces:
            piece['nominal_start'] = piece['a']
        handoffs = []
        for i,(left,right) in enumerate(zip(pieces,pieces[1:])):
            anchor = right['a']
            if left['b']!=anchor:
                continue
            # A short cue between two changes must still have a solo body.
            # Keep both overlaps local and clear of any earlier transition.
            before=anchor-left['nominal_start']
            after=right['b']-anchor
            radius=min(CROSSFADE_FRAMES//2,max(1,before//(3 if i else 2)),
                       max(1,after//(3 if i+2<len(pieces) else 2)))
            # Resolve shortens a fade if the two ramps consume the whole clip.
            # Constrain the shared edit before deriving either side's source trim.
            earliest=left.get('transition_in',{}).get('end_frame',left['a'])+1
            lo = max(right['stem']['render_start'],earliest,anchor-min(radius,before//2))
            # Only the closing song may continue over the freeze frame.
            reserve=2 if right['b']==end else 1
            latest=min(story_end,left['stem']['render_end'],right['b']-reserve)
            hi = min(latest,anchor+min(radius,after//2))
            source = right['stem']
            marker = markers.get(anchor)
            handoff=(source['match'].get('same_recording')
                     if source['row']['path']==left['stem']['row']['path'] else None)
            hit = None
            if (marker and not handoff
                    and source['window']['kind'] in ('argument','menace','conflict','danger','action')):
                offset = _source_frame(source['level'],anchor-source['render_start'])
                try:
                    profile = analyze(job,source['row']['path'],work)
                    hit = measured_accent(profile,source['match']['start_s'],offset,anchor,max(lo,left['a']+1),
                                          min(hi,right['b']-1))
                except (ValueError,OSError,subprocess.SubprocessError):
                    pass
            if hit and originals:
                hit_offset = _source_frame(source['level'],hit['frame']-source['render_start'])
                if hit_offset!=offset+hit['frame']-anchor:
                    hit = None
            if hit:
                lo = hi = hit['frame']
            elif right['b']==end and lo<anchor:
                # A verified hit keeps its measured attack. For a crossfade
                # shorten the common overlap first, leaving the closing ramp.
                hi=min(hi,max(anchor,end-CLOSING_FADE_FRAMES-1))
            if hi<=lo and not hit:
                # Extremely short remaining intervals can still cross on one
                # frame at a verified source edge without inventing a hard cut.
                hi = min(latest,anchor+1)
                lo = max(right['stem']['render_start'],earliest,min(anchor-1,hi-1))
            if hi<=lo and not hit:
                raise ValueError('两首音乐的保留窗口没有可用交接帧')
            if originals and hi>lo:
                lo,hi=clear_handoff(left,right,lo,hi,anchor,leading_pause=bool(run_start and left['a']==run_start),
                                    ending=right['b']==end)
            alignment=None
            if not hit and not handoff and hi-lo>=6:
                try:
                    alignment=aligned_overlap(job,work,left['stem'],source,anchor,lo,hi)
                except (OSError,ValueError,subprocess.SubprocessError):
                    pass
                if alignment:
                    # Only shrink inside the verified handles. Neither source
                    # offset nor the dramatic anchor may be moved to chase BPM.
                    lo,hi=alignment['start_frame'],alignment['end_frame']
            ident = f'music-{len(transitions)+1:02d}'
            junction = dict(id=ident,kind='crossfade' if hi>lo else 'beat_cut',start_frame=lo,end_frame=hi,
                             anchor_frame=min(hi,max(lo,anchor)))
            right.update(a=lo,transition_in=junction)
            left.update(b=hi,transition_out=junction)
            detail = dict(**junction,dramatic_frame=anchor,model_evidence=marker,measured_beat=hit,
                          change_reason=source['window'].get('change_reason') or source['window'].get('reason','剧情段落切换'),
                          hard_boundary=bool(source['window'].get('hard_boundary')),
                          from_source=str(left['stem']['row']['path']),to_source=str(source['row']['path']))
            if handoff:
                detail.update(same_recording=True,source_handoff=handoff)
            elif alignment:
                detail.update(pulse_alignment=alignment,decision='交叉淡化起止落在两曲共同的实测低频脉冲，保留剧情切点')
            elif marker and not hit:
                detail['decision'] = '戏点附近未确认两帧以内可用的进曲重拍，采用交叉淡化'
            transitions.append(detail)
            handoffs.append((i,detail))
        run_outputs = []
        for piece in pieces:
            stem = piece['stem']
            start,stop = piece['a'],piece['b']
            row,window,match = stem['row'],stem['window'],stem['match']
            offset,exit_at = start-stem['render_start'],stop-stem['render_start']
            if offset<0 or exit_at>stem['render_end']-stem['render_start']:
                raise ValueError('配乐源句柄不足以承接时间线上实际交叠')
            fade = dict(fade_in=0,fade_out=0)
            joins = {}
            for side,key in (('in','transition_in'),('out','transition_out')):
                if key in piece:
                    joins[key] = piece[key]
                    fade['fade_'+side] = piece[key]['end_frame']-piece[key]['start_frame']
            budget=stop-start-1
            if run_start and start==run_start and 'transition_in' not in joins:
                fade['fade_in'] = min(4,(stop-start)//3,budget-fade['fade_out'])
            if run_end<end and stop==run_end and 'transition_out' not in joins:
                fade['fade_out'] = min(4,(stop-start)//3,budget-fade['fade_in'])
            if stop==end:
                fade['fade_out'] = min(CLOSING_FADE_FRAMES,budget-fade['fade_in'])
                joins['closing_fade'] = dict(start_frame=end-fade['fade_out'],end_frame=end)
            if min(fade.values())<0 or sum(fade.values())>budget or (stop==end and not fade['fade_out']):
                raise ValueError('配乐交接须留出至少一帧独立原声，片尾须保留实际淡出')
            indexes = [i for i,s in enumerate(sections) if s['start_frame']<stop and s['end_frame']>start]
            passages = source_passages(stem,start,stop,native=originals)
            if not passages:
                raise ValueError('配乐片段缺少可核对的原曲来源')
            selection = dict(emotion=labels[window['kind']],score_kind=window['kind'],scene_intensity=window['intensity'],
                             trigger_line=window.get('trigger_line'),reason=window.get('reason','持续铺底'),
                             window_start_frame=window['start_frame'],hard_boundary=bool(window.get('hard_boundary')),
                             change_reason=window.get('change_reason') or window.get('reason','剧情段落切换'),
                             requested_kind=window.get('requested_kind',window['kind']),
                             section_indexes=indexes,section_shape=window['section_shape'],arc=window['arc'],
                             library_source=str(row['path']),music_identity=stem['identity'],
                             start_s=start/FPS,end_s=stop/FPS,library_source_in_s=passages[0]['source_in_s'],
                             library_source_out_s=passages[0]['source_out_s'],library_passages=passages,
                             fade_in_s=fade['fade_in']/FPS,fade_out_s=fade['fade_out']/FPS,native_fades=fade,
                 excerpt_selection=match,dialogue_density=dialogue_weight(window),dialogue_duck_db=0.,
                             normalization=stem['level'],**joins)
            if originals:
                rows,joins=clip_rows(selection,len(cues))
                outputs.extend(rows)
                transitions.extend(joins)
            else:
                output = dict(role='music',path=str(stem['target']),source_in_s=offset/FPS,source_out_s=exit_at/FPS,
                              record_start_s=start/FPS,gain_db=0.,**selection)
                run_outputs.append(output)
                outputs.append(output)
            cues.append(selection)
        if not originals:
            for index,junction in handoffs:
                if junction['kind']=='crossfade':
                    junction['meter'] = overlap_meter(run_outputs[index],run_outputs[index+1],
                                                      junction['start_frame'],junction['end_frame'],job['ffmpeg'])
    if originals:
        calibrate(job,cues,outputs,transitions)
    return cues,outputs,transitions


def _song_changes(cues):
    """Report the actual edit, including new entrances after retained source audio."""
    from music_arrangement import FPS
    changes=[]
    for prior,cue in zip(cues,cues[1:]):
        if prior['library_source']==cue['library_source']:
            continue  # The same recording resumed after a pause, not a song change.
        join=cue.get('transition_in')
        frame=join['anchor_frame'] if join else round(cue['start_s']*FPS)
        changes.append(dict(frame=frame,second=frame/FPS,dramatic_frame=cue['window_start_frame'],
                            kind=join['kind'] if join else 'after_gap',
                            start_frame=join['start_frame'] if join else frame,
                            end_frame=join['end_frame'] if join else frame,
                            from_source=prior['library_source'],to_source=cue['library_source'],
                            hard_boundary=cue['hard_boundary'],change_reason=cue['change_reason'],
                            requested_kind=cue['requested_kind'],selected_kind=cue['score_kind']))
    return changes


def _musical_change(job,work,windows,stems,pool,catalog,labels,attempts,blocked,notes,
                    sections,cues,tail_frames,audit,picture):
    """Keep the approved first source intact while auditioning at a measured release."""
    from music_arrangement import FPS,phrase_windows
    from music_phrasing import musical_exit

    if not audit.get('listen_for_exit') or len(stems)!=1 or not stems[0]:
        return windows,stems
    point=musical_exit(job,work,stems[0],sections,blocked,FPS,picture)
    if not point:
        return windows,stems
    at,proof=point
    why=('实测原曲乐句即将重复，按原情绪切入另一首'
         if proof.get('repetition_avoided') else '长段的情绪持续，在首曲实测收弱处转换织体')
    lead=dict(windows[0],start_frame=at,narrative_boundary='phrase',hard_boundary=False,
              change_reason=why,prefer_distinct=True,reason=why,phrase_evidence=proof,
              trigger_line=None,beat_entrance=False,arc='steady',music_treatment='enter')
    for key in ('turn_support','activity_phrase','resolve_at','evidence','evidence_type','timing'):
        lead.pop(key,None)
    proposed=[_trim_blocked_ends(w,blocked) for w in phrase_windows([windows[0],lead],sections,cues,tail_frames)]
    audit['choices'].append(dict(frame=at,kind=lead['kind'],reason=why,basis=proof))
    incoming,=_pick_windows(job,work,proposed[1:],pool,catalog,labels,attempts,blocked,notes)
    if not incoming:
        return windows,stems
    # Output trims remain inside the verified source and the first excerpt
    # retains its original measurement receipt. Never shift its source offset.
    outgoing=dict(stems[0],window=proposed[0],end=at,render_end=proposed[0]['render_end'])
    return proposed,[outgoing,incoming]


def render_music(job,work,lines,cues,frames,report,activity=None,original=None,original_receipt=None,*,
                 picture=(),retained_music=(),tail_frames=None,originals=True,source_rows=()):
    from audio_track_contract import TAIL_FREEZE_FRAMES
    from music_arrangement import (CONFLICT_SCORE,FPS,PLAN_VERSION,bridge_reactions,carry_family_warmth,
        continuous_windows,mark_conflict_escalation,observed_picture,script_music_pauses,uncovered_intervals,validate_sections)
    from music_gain import MUSIC_ACTIVE_PEAK_DBFS,MUSIC_METER_PEAK_DBTP
    from music_phrasing import describe_recordings
    from music_playback import playback_coverage
    from music_sections import LABELS,check_social_context,mark_business_context,plan_sections,score_resolved_asides
    from music_turn import reveal_pauses
    from pipeline_metrics import stage

    work = Path(work)
    job=dict(job,_music_originals=originals)
    tail_frames=TAIL_FREEZE_FRAMES if tail_frames is None else tail_frames
    pool = candidate_paths(job)
    job['_single_requested_music']=len(pool)==1 and pool[0]['explicit']
    labels = {**LABELS,CONFLICT_SCORE:'激烈对峙'}
    with stage(report,'标注每段的剧情处境和配乐切点'):
        observed=observed_picture(picture,report)
        if (pool and job.get('_score_workspace') and 'editorial_sound_spots' not in report
                and not job['_single_requested_music']):
            from music_sections import observe_timeline_scenes
            observe_timeline_scenes(job,work,observed,report)
        sections,narrative = plan_sections(job if pool else dict(job,music_semantic=False),work,lines,cues,
                                            report.get('story_beats',[]),frames,picture=observed)
        validate_sections(sections,frames,LABELS)
    if job.get('_cancel_file'):
        from native.state import check_cancel
        check_cancel(job,work)
    carry_family_warmth(sections,lines)
    check_social_context(sections,lines,cues,report.get('story_beats',()),observed)
    bridge_reactions(sections)
    arrivals = [row for row in report.get('editorial_sound_spots',{}).get('events',[]) if row['effect']=='entrance']
    mark_conflict_escalation(sections,arrivals)
    sections = [dict(s,label=LABELS[s['kind']],score_label=labels[s.get('score_kind',s['kind'])]) for s in sections]
    end = frames+tail_frames if frames else 0
    requested_pauses = script_music_pauses(lines,cues,frames)
    playback = playback_coverage(report.get('story_beats',()),cues,
                                 report.get('embedded_music',{}).get('segments',()),source_rows)
    retained = [dict(row,start_frame=max(0,row['start_frame']),end_frame=min(frames,row['end_frame']))
                for row in (*retained_music,*playback) if isinstance(row,dict) and type(row.get('start_frame')) is int and type(row.get('end_frame')) is int
                and max(0,row['start_frame'])<min(frames,row['end_frame']) and row.get('evidence')]
    source_spans = [(s['start_frame'],s['end_frame']) for s in retained]
    pauses = [dict(s,start_frame=a,end_frame=b,start_s=a/FPS,end_s=b/FPS) for s in requested_pauses
              for a,b in uncovered_intervals(s['start_frame'],s['end_frame'],source_spans)]
    blocked = [(s['start_frame'],s['end_frame']) for s in pauses+retained]
    reaction_pauses=reveal_pauses(sections,lines,cues,frames,blocked) if pool else []
    catalog = MusicCatalog(job)
    narrative['continued_turns']=[]
    spoken_turns={e['frame'] for e in report.get('editorial_sound_spots',{}).get('events',())
                  if job.get('_score_workspace') and e.get('kind')=='speech' and e.get('evidence')=='spoken'
                  and e.get('effect')=='shock_line' and type(e.get('frame')) is int
                  and type(e.get('native_frame')) is int and e.get('quote')}
    protected=[*blocked,*((p['start_frame'],p['end_frame']) for p in reaction_pauses)]
    recording_plan=dict(enabled=len(pool)>1,choices=[],
                        available_frames=sum(b-a for a,b in uncovered_intervals(0,frames,protected)))
    windows = continuous_windows(sections,cues,tail_frames,narrative.get('beat_cut_candidates',()),
                                 story_beats=report.get('story_beats',()),picture=observed,lines=lines,
                                  decisions=narrative['continued_turns'],spoken_turns=spoken_turns,
                                  observations=report.get('editorial_sound_spots',{}).get('picture_observations',()),
                                  protected=protected,recording_plan=recording_plan)
    score_resolved_asides(windows,sections,lines,cues,report.get('story_beats',()))
    if pool and not job['_single_requested_music']:
        mark_business_context(windows,sections,lines,cues,report.get('story_beats',()))
    # Keep a reaction pause inside its cue. A real cut takes precedence
    # when it would remove the handles for the incoming cue.
    if reaction_pauses:
        reaction_pauses=[s for s in reaction_pauses if not any(s['start_frame']-4<=w['start_frame']<=s['end_frame']+4
                         and w.get('hard_boundary') for w in windows)]
        blocked.extend((s['start_frame'],s['end_frame']) for s in reaction_pauses)
    windows = [_trim_blocked_ends(window,blocked) for window in windows]
    attempts,notes = [],[]
    if originals and job.get('evidence_cache'):
        # Local to this render. The next run hashes the songs anew, even if
        # their paths, sizes and timestamps still match.
        job['_music_source_fingerprints']={}
    with stage(report,'按剧情续铺配乐并核对实际换曲声能'):
        stems=_pick_windows(job,work,windows,pool,catalog,labels,attempts,blocked,notes)
        windows,stems=_musical_change(job,work,windows,stems,pool,catalog,labels,attempts,blocked,notes,
                                      sections,cues,tail_frames,recording_plan,observed)
        usable = _extend_available(job,work,windows,stems,attempts,blocked)
        planned,outputs,transitions = _timeline_music(job,work,usable,sections,labels,narrative,blocked,end,
                                                     originals=originals,notes=notes)
    narrative['music_windows']=[{key:w[key] for key in
        ('start_frame','end_frame','kind','hard_boundary','narrative_boundary','change_reason',
         'music_treatment','evidence_type','turn_support','scene_pickup','activity_phrase','resolve_at',
          'prefer_distinct','phrase_evidence','formal_context','opening_pickup','business_context') if key in w}
        for w in windows]
    intervals = [(round(s['start_s']*FPS),round(s['end_s']*FPS)) for s in planned]
    gaps = list(uncovered_intervals(0,end,intervals+blocked))
    reason = '没有可配置的音乐素材' if not pool else '抽测候选均未提供可用的足长选段或可接续的同曲乐句'
    causes = {tuple(n['record_frames']):n['reason'] for n in notes if n.get('unscored')}
    missing = [dict(start_frame=a,end_frame=b,start_s=a/FPS,end_s=b/FPS,reason=causes.get((a,b),reason))
               for a,b in gaps]
    action_ends={w['start_frame']:w['activity_phrase']['release_frame'] for w in windows
                 if (w.get('activity_phrase') or {}).get('activity')=='combat'}
    for s in sections:
        indexes = [i+1 for i,(a,b) in enumerate(intervals) if a<s['end_frame'] and b>s['start_frame']]
        primary = max(indexes,key=lambda i:min(intervals[i-1][1],s['end_frame'])-max(intervals[i-1][0],s['start_frame']),
                      default=None)
        s.update(music_cue=primary,music_cues=indexes)
        # Preserve the model's story label. Only report an action override
        # for a passage which actually received the new action recording.
        if primary and action_ends:
            cue=planned[primary-1]
            at=cue['window_start_frame']
            if cue['score_kind']=='action' and at<=s['start_frame']<action_ends.get(at,at):
                s.update(score_kind='action',score_label=labels['action'],score_reason=cue['change_reason'])
                if s['start_frame']==at:
                    s.update(music_bridge=False,carry=False)
        s['music_decision'] = ('延续同场音乐铺底' if not s['score'] else '采用连续配乐') if indexes else (
                              '已标明的停乐、揭示留白或原带音乐区间' if not any(uncovered_intervals(s['start_frame'],s['end_frame'],blocked))
                              else reason)
        if any(p['start_frame']<s['end_frame'] and p['end_frame']>s['start_frame'] for p in reaction_pauses):
            s['music_decision']+='。重要揭示说完后短暂保留原声'
    reasons = '。'.join(dict.fromkeys(m['reason'] for m in missing))
    exception = f'还有 {sum(b-a for a,b in gaps)/FPS:g} 秒没有可用配乐。{reasons}。' if gaps else ''
    if exception:
        report.setdefault('warnings',[]).append(exception)
    coverage = dict(start_frame=0,end_frame=end,uncovered_frames=sum(b-a for a,b in gaps),
                    new_music_frames=end-sum(b-a for a,b in uncovered_intervals(0,end,intervals)),
                    retained_music_frames=end-sum(b-a for a,b in uncovered_intervals(0,end,
                        [(s['start_frame'],s['end_frame']) for s in retained])),
                    script_pause_frames=sum(s['end_frame']-s['start_frame'] for s in pauses),
                    reveal_pause_frames=sum(s['end_frame']-s['start_frame'] for s in reaction_pauses))
    notes.extend(dict(record_frames=r['record_frames'],source=r['continued'],reason=r['reason'])
                 for r in attempts if r.get('continued_successfully'))
    changes=_song_changes(planned)
    recording_plan['available_frames']=sum(b-a for a,b in uncovered_intervals(0,frames,blocked))
    describe_recordings(recording_plan,planned,pool,catalog,attempts,blocked,FPS)
    connected={t['dramatic_frame'] for t in transitions if t.get('same_recording')}
    narrative['continued_turns'].extend(dict(frame=n['record_frames'][0],kind=n['requested_kind'],
                                            reason=n['reason'],handoff=n['handoff']) for n in notes
                                        if n.get('same_recording') and n['record_frames'][0] in connected)
    narrative['continued_turns'].sort(key=lambda turn:turn['frame'])
    for w in windows:
        if not w.get('hard_boundary'):
            continue
        first,last=w['start_frame'],w['end_frame']
        if not any(uncovered_intervals(first,last,blocked)):
            why='该段已由原音乐或剧本停乐覆盖'
        elif any(a<last and b>first for a,b in gaps):
            why='该段未能配满，保留重要换曲分界并标明未覆盖区间'
        elif job['_single_requested_music']:
            why='只指定了一首原曲，本段按原曲连续铺设，未另行换曲'
        else:
            continue
        notes.append(dict(record_frames=[first,last],hard_boundary=True,change_reason=w.get('change_reason'),
                          reason=why))
    report['music_plan'] = dict(version=PLAN_VERSION,status=('limited' if planned or retained else 'unavailable') if gaps else 'complete',
        song_count=recording_plan['distinct_recordings'],recording_plan=recording_plan,
        exception=exception,cues=planned,sections=sections,
        pauses=sorted(pauses+reaction_pauses,key=lambda s:s['start_frame']),
        script_pause_requests=requested_pauses,source_music=retained,coverage=coverage,
        transitions=transitions,song_changes=changes,unscored_beats=missing,selection_notes=notes,
        candidate_count=len(pool),single_requested_music=bool(job['_single_requested_music']),
        auditions=attempts,rejected_files=len(catalog.rejected),
        excluded_adjacent_files=len(catalog.neighbor_hits),neighboring_sources_without_fingerprints=catalog.unknown_neighbors,
        narrative_analysis=narrative,dialogue_dependent_processing=False,normalization_target_active_p85_dbfs=MUSIC_ACTIVE_PEAK_DBFS,
        normalization_true_peak_ceiling_dbtp=MUSIC_METER_PEAK_DBTP,selection_method='continuous_narrative_score',
         media_reference='original' if originals else 'rendered',listening_status='waveform_analyzed')
    return outputs
