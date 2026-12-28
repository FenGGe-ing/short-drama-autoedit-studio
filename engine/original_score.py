"""Write measured source passages as editable Resolve audio clips."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from audio_mix_preview import RATE, SAMPLES_PER_FRAME, window
from dialogue_loudness import native_gain_step
from music_arrangement import CLOSING_FADE_FRAMES, FPS
from music_gain import (MUSIC_ACTIVE_PEAK_DBFS, MUSIC_METER_PEAK_DBTP, MUSIC_METER_WINDOW_S,
                        measure_audio, music_peak_envelope)


def source_passages(stem, start, end, *, native=False):
    """Map the measured source ranges and the available end of each original handle."""
    level=stem['level']
    loop=level.get('phrase_join')
    origin=stem['render_start']
    first=stem['match']['start_s']
    verified=level['source_passage_frames']
    passages=[]

    def add(at,source,length):
        lo,hi=max(start,origin+at),min(end,origin+at+length)
        if lo<hi:
            passage=dict(start_frame=lo,end_frame=hi,
                         source_in_s=round(first+(source+lo-origin-at)/FPS,5),
                         source_out_s=round(first+(source+hi-origin-at)/FPS,5))
            if native:
                passage['verified_end_frame']=origin+at+verified-source
            passages.append(passage)

    if loop:
        width,period=loop['overlap_frames'],loop['period_frames']
        add(0,0,loop['exit_frame']+width)
        for at in range(loop['exit_frame'],end-origin,period):
            add(at,loop['start_frame'],period+width)
    else:
        add(0,0,verified)
    return passages


def _fade_in_room(passages):
    first=passages[0]
    return (passages[1]['start_frame'] if len(passages)>1 else first['end_frame'])-first['start_frame']-1


def _fit_passages(passages, fade_in, fade_out):
    """Keep a same-song seam only if it leaves room for the required edge fade."""
    if not passages:
        return [],0,[]
    # When a cue starts or ends within a seam, keep the side covering the edge.
    eligible=passages
    if len(eligible)>1 and eligible[0]['start_frame']==eligible[1]['start_frame']:
        eligible=eligible[1:]
    if len(eligible)>1 and eligible[-2]['end_frame']==eligible[-1]['end_frame']:
        eligible=eligible[:-1]
    end=eligible[-1]['end_frame']
    best,available=eligible,0
    checked=[]
    for index in range(len(eligible)-1,-1,-1):
        passage=eligible[index]
        room=0
        if passage['verified_end_frame']>=end:
            entry_end=eligible[index-1]['end_frame'] if index else passage['start_frame']+fade_in
            room=max(0,end-entry_end-1)
            if index==len(eligible)-1 or room>available:
                extended=dict(passage,end_frame=end,
                              source_out_s=round(passage['source_out_s']+(end-passage['end_frame'])/FPS,5))
                best,available=eligible[:index]+[extended],room
        checked.append(dict(start_frame=passage['start_frame'],verified_end_frame=passage['verified_end_frame'],
                            fade_out_frames=room))
        if available>=fade_out:
            break
    # A loop seam has two measured handles. Reclaim one frame *inside*
    # that overlap when a pause or the tail would otherwise meet it exactly.
    # Keep the other end of the overlap fixed and trim the actual source too.
    if len(best)>1:
        if available<fade_out and best[-2]['end_frame']-best[-1]['start_frame']>1:
            prev=best[-2]
            best[-2]=dict(prev,end_frame=prev['end_frame']-1,source_out_s=round(prev['source_out_s']-1/FPS,5))
            available+=1
            checked[len(eligible)-len(best)]['fade_out_frames']=available
        if _fade_in_room(best)<fade_in and best[0]['end_frame']-best[1]['start_frame']>1:
            following=best[1]
            best[1]=dict(following,start_frame=following['start_frame']+1,
                         source_in_s=round(following['source_in_s']+1/FPS,5))
    return best,available,checked


def clear_handoff(left, right, first, stop, anchor, *, leading_pause=False, ending=False):
    """Find a positive overlap supported by each pair of native clip edges."""
    candidates=[(a,b) for a in range(first,stop) for b in range(a+1,stop+1)]
    candidates.sort(key=lambda span:(max(span[0]-anchor,anchor-span[1],0),span[0]-span[1],
                                     abs(sum(span)-2*anchor)))
    previous=left.get('transition_in')
    previous_width=previous['end_frame']-previous['start_frame'] if previous else 0
    wanted=CLOSING_FADE_FRAMES if ending else 0
    fallback=None
    for a,b in candidates:
        # Candidates crossing the dramatic anchor come first. If one fits,
        # do not move the change off that frame for a longer closing fade.
        if fallback is not None and not a<=anchor<=b:
            break
        if not left['a']<a<b<right['b']:
            continue
        width=b-a
        lead=min(4,(b-left['a'])//3,a-left['a']-1) if leading_pause else previous_width
        before,before_room,_=_fit_passages(source_passages(left['stem'],left['a'],b,native=True),lead,width)
        if (not before or before[0]['start_frame']!=left['a'] or before[-1]['end_frame']!=b
                or before_room<width or before[-1]['start_frame']>=a or _fade_in_room(before)<previous_width):
            continue
        after,after_room,_=_fit_passages(source_passages(right['stem'],a,right['b'],native=True),width,wanted)
        if (not after or after[0]['start_frame']!=a or after[-1]['end_frame']!=right['b']
                or after[0]['end_frame']<=b or _fade_in_room(after)<width or (ending and not after_room)):
            continue
        if after_room>=wanted:
            return a,b
        if fallback is None or after_room>fallback[0]:
            fallback=after_room,(a,b)
    if fallback is not None:
        return fallback[1]
    raise ValueError(f'第 {anchor} 帧的换曲缺少可用于交叉淡化的已实测原曲句柄')


def clip_rows(selection, index):
    """One native clip for each contiguous source range, including repeat handles."""
    fades=selection['native_fades']
    closing=selection.get('closing_fade')
    wanted=CLOSING_FADE_FRAMES if closing else fades['fade_out']
    passages,available,checked=_fit_passages(selection['library_passages'],fades['fade_in'],wanted)
    if (not passages or passages[0]['start_frame']!=round(selection['start_s']*FPS)
            or passages[-1]['end_frame']!=round(selection['end_s']*FPS)):
        raise ValueError('已实测的原曲句柄未覆盖完整配乐段')
    selection.update(library_passages=[{key:value for key,value in passage.items() if key!='verified_end_frame'}
                                        for passage in passages],
                     library_source_in_s=passages[0]['source_in_s'],library_source_out_s=passages[0]['source_out_s'])
    track_rows=[]
    joins=[]
    source=str(Path(selection['library_source']).resolve())
    cues={key:selection[key] for key in ('emotion','score_kind','scene_intensity','trigger_line',
          'section_indexes','arc','music_identity')}
    for passage in passages:
        first,stop=passage['start_frame'],passage['end_frame']
        track_rows.append(dict(cues,role='music',path=source,library_source=source,
            source_in_s=passage['source_in_s'],source_out_s=passage['source_out_s'],
            library_source_in_s=passage['source_in_s'],library_source_out_s=passage['source_out_s'],
            record_start_s=first/FPS,record_length_frames=stop-first,gain_db=0.,
            music_reference='original',score_cue=index,native_fades=dict(fade_in=0,fade_out=0)))
    for position,(outgoing,incoming) in enumerate(zip(track_rows,track_rows[1:]),1):
        start=round(incoming['record_start_s']*FPS)
        stop=round(outgoing['record_start_s']*FPS)+outgoing['record_length_frames']
        if stop<=start:
            raise ValueError('同曲乐句的原曲区间缺少实测交叠')
        join=dict(id=f'phrase-{index}-{position}',kind='crossfade',
                  start_frame=start,end_frame=stop,anchor_frame=start)
        outgoing['transition_out']=incoming['transition_in']=join
        outgoing['native_fades']['fade_out']=incoming['native_fades']['fade_in']=stop-start
        joins.append(dict(join,reason='使用同一首原曲的下一段乐句'))
    for row,side in ((track_rows[0],'in'),(track_rows[-1],'out')):
        field='fade_'+side
        edge='transition_'+side
        if edge in selection:
            row[edge]=selection[edge]
        length=selection['native_fades'][field]
        other=row['native_fades']['fade_out' if side=='in' else 'fade_in']
        if edge in row and length+other>=row['record_length_frames']:
            raise ValueError('换曲与同曲乐句争用淡化区间')
        width=min(length,row['record_length_frames']-other-1)
        row['native_fades'][field]=fades[field]=width
        selection[field+'_s']=width/FPS
    if any(min(r['native_fades'].values())<0 or sum(r['native_fades'].values())>=r['record_length_frames']
           for r in track_rows):
        raise ValueError('原曲乐句交接须留出至少一帧独立播放')
    if closing:
        last=track_rows[-1]
        end=closing['end_frame']
        width=last['native_fades']['fade_out']
        if width<1:
            raise ValueError('原曲末段缺少可用的尾淡帧')
        last.update(closing_fade=dict(start_frame=end-width,end_frame=end),fade_out_s=width/FPS)
        for row in track_rows:
            row['ending_music']=True
        selection['closing_fade']=last['closing_fade']
        if width<CLOSING_FADE_FRAMES:
            reason=dict(requested_frames=CLOSING_FADE_FRAMES,available_frames=available,handles=checked,
                        reason='已检查能连续覆盖末帧的原曲句柄，扣除入淡并预留一帧独立播放后计算尾淡余量')
            last['closing_fade_reason']=selection['closing_fade_reason']=reason
    return track_rows,joins


def _receipt_digest(key, result):
    data=json.dumps([key,result],sort_keys=True,allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _meter_sources(job, rows):
    """Bind measurements to complete songs. Never rely on a title or a catalog ID."""
    if not job.get('evidence_cache') or not rows:
        return None
    from local_evidence import asset_identity, fingerprint
    try:
        ffmpeg=asset_identity(job['ffmpeg'])
        sources={}
        verified=job.get('_music_source_fingerprints')
        for path in dict.fromkeys(r['path'] for r in rows):
            if verified:
                identity=asset_identity(path)
                prior=verified.get(identity[0])
                if prior is not None:
                    if prior[:-1]!=identity:
                        raise ValueError('原曲在选段和计量之间发生变化')
                    sources[path]=prior
                    continue
            source,digest,state=fingerprint(Path(path))
            sources[path]=[str(source.resolve()),*state,digest]
            if verified is not None:
                verified[sources[path][0]]=sources[path]
        return ffmpeg,sources
    except OSError:
        # A missing cache dependency cannot substitute for an actual decode.
        return None


def verify_passage(job, path, offset, length, duration, bpm, decode):
    """Reuse measured continuity, never a song choice, fade, gain or timeline edit."""
    from local_evidence import asset_identity, cache_path, cached_json, save
    from music_passage import audible_passage, extend_passage

    cache=None
    sources=_meter_sources(job,[dict(path=str(path))])
    if sources:
        ffmpeg,files=sources
        # Include the complete recording digest even if a replacement preserves
        # the original file size and modification time.
        key=[ffmpeg,files[str(path)],offset,length,duration,bpm,FPS,RATE,SAMPLES_PER_FRAME]
        try:
            cache=cache_path(job,'original-music-passage-v1',key)
            saved=cached_json(cache)
            if isinstance(saved,dict):
                level=saved.get('result')
                if (isinstance(level,dict) and _receipt_digest(cache.stem,level)==saved.get('digest')
                        and level['source_passage_frames']==length
                        and level['contiguous_source_frames']+level['repeated_music_frames']==duration
                        and bool(level['phrase_join'])==(length<duration)):
                    return level
        except (OSError,ValueError,TypeError,KeyError,RecursionError):
            pass

    raw=decode(job,path,RATE,2,length/FPS,seek=('-ss',str(offset)),trim_silence=False)
    if len(raw)<length*SAMPLES_PER_FRAME:
        raise ValueError('所选音乐源乐句短于实际需要')
    raw=raw[:length*SAMPLES_PER_FRAME]
    continuity=audible_passage(raw)
    loop=None
    if length<duration:
        extended,loop=extend_passage(raw,duration,bpm)
        continuity=audible_passage(extended)
    contiguous=loop['exit_frame'] if loop else length
    level=dict(source_passage_frames=length,phrase_join=loop,source_continuity=continuity,
               contiguous_source_frames=contiguous,repeated_music_frames=duration-contiguous,fades_baked=False)
    if cache:
        if asset_identity(job['ffmpeg'])!=ffmpeg or asset_identity(path)!=files[str(path)][:-1]:
            raise ValueError('原曲或解码器在核验乐句期间发生变化')
        try:
            save(cache,dict(result=level,digest=_receipt_digest(cache.stem,level)))
        except (OSError,ValueError,TypeError):
            pass
    return level


def _measure_window(job, rows, first, stop, sources, fades=None):
    """Cache raw measurements only. Gain decisions always use the current policy."""
    cache=None
    if sources:
        from local_evidence import cache_path, cached_json, save
        ffmpeg,files=sources
        # Every input used by audio_mix_preview.window for an original music row.
        selected=[[files[r['path']],r['source_in_s'],r['source_out_s'],r['record_start_s'],
                   r['record_length_frames'],r['native_fades'],r['gain_db'],r.get('has_audio',True),
                   r.get('native_route'),r.get('dialogue_normalization',{}).get('source_measurement',{}).get('channels')]
                  for r in rows]
        key=[ffmpeg,selected,first,stop,fades,FPS,RATE,MUSIC_METER_WINDOW_S]
        if any('gain_envelope' in r for r in rows):
            key.append([r.get('gain_envelope') for r in rows])
        try:
            cache=cache_path(job,'original-music-meter-v1',key)
            saved=cached_json(cache)
            if isinstance(saved,dict):
                result=saved.get('result')
                if (isinstance(result,dict) and _receipt_digest(cache.stem,result)==saved.get('digest')
                        and result['meter']['samples']==(stop-first)*SAMPLES_PER_FRAME
                        and result['meter']['channels']==2 and result['meter']['sample_rate']==RATE
                        and (fades is None or result['envelope']['active_windows']>0)):
                    return result
        except (OSError,ValueError,TypeError,KeyError,RecursionError):
            pass
    data=window(job,rows,first,stop)
    result={}
    if fades is not None:
        result['envelope']=music_peak_envelope(data,fade_in_s=fades[0],fade_out_s=fades[1])
    result['meter']=measure_audio(data,ffmpeg=job['ffmpeg'])
    if cache:
        from local_evidence import asset_identity
        if (asset_identity(job['ffmpeg'])!=ffmpeg
                or any(asset_identity(row['path'])!=files[row['path']][:-1] for row in rows)):
            raise ValueError('原曲或解码器在计量期间发生变化')
        try:
            save(cache,dict(result=result,digest=_receipt_digest(cache.stem,result)))
        except (OSError,ValueError,TypeError):
            pass
    return result


def calibrate(job, cues, rows, transitions):
    """Translate the measured level of the chosen original music into clip gain."""
    tracks={index:[] for index in range(len(cues))}
    for row in rows:
        tracks[row['score_cue']].append(row)
    ceiling=MUSIC_METER_PEAK_DBTP
    sources=_meter_sources(job,rows)
    def measure(index):
        cue=cues[index]
        first,stop=(round(cue[field]*FPS) for field in ('start_s','end_s'))
        return _measure_window(job,tracks[index],first,stop,sources,(cue['fade_in_s'],cue['fade_out_s']))

    # Independent songs can be measured together. Bound the extra stereo PCM
    # and FFmpeg buffers, and keep all final gain/transition decisions in order.
    if len(cues)>1 and all(c['end_s']-c['start_s']<=90 for c in cues):
        with ThreadPoolExecutor(max_workers=2) as workers:
            measurements=list(workers.map(measure,tracks))
    else:
        measurements=list(map(measure,tracks))
    for index,cue in enumerate(cues):
        envelope=measurements[index]['envelope']
        measured=measurements[index]['meter']
        peak=max(value for value in (measured['true_peak_dbtp'],measured['sample_peak_dbfs']) if value is not None)
        gain=native_gain_step(min(24.,MUSIC_ACTIVE_PEAK_DBFS-envelope['p85_dbfs'],ceiling-peak-.05))
        cue['normalization']=dict(cue['normalization'],mode='native_clip_gain',original_measurement=measured,
                                  active_peak_before=envelope,gain_db=gain,clip_gain_db=gain,
                                  active_p85_after_dbfs=round(envelope['p85_dbfs']+gain,3),dynamic_processing=False)
        for row in tracks[index]:
            row['gain_db']=gain

    # Check the actual sum of the two current gains and the two native fades.
    # A shared song gain also covers its internal loop joints.
    outgoing={row['transition_out']['id']:row for row in rows if 'transition_out' in row}
    incoming={row['transition_in']['id']:row for row in rows if 'transition_in' in row}
    crossfades=[join for join in transitions if join['kind']=='crossfade']
    previous={}
    def mix(join):
        ident=join['id']
        pair=[outgoing[ident],incoming[ident]]
        gains=tuple(r['gain_db'] for r in pair)
        if ident not in previous or previous[ident][0]!=gains:
            result=_measure_window(job,pair,join['start_frame'],join['end_frame'],sources)
            previous[ident]=(gains,result['meter'])
        return previous[ident][1]

    for join in crossfades:
        measured=mix(join)
        peak=max((v for v in (measured['true_peak_dbtp'],measured['sample_peak_dbfs']) if v is not None),default=None)
        if peak is not None and peak>ceiling:
            trim=native_gain_step(ceiling-peak-.05)
            for index in {outgoing[join['id']]['score_cue'],incoming[join['id']]['score_cue']}:
                level=cues[index]['normalization']
                for field in ('gain_db','clip_gain_db','active_p85_after_dbfs'):
                    level[field]=round(level[field]+trim,3)
                for row in tracks[index]:
                    row['gain_db']=level['gain_db']
    for join in crossfades:
        measured=mix(join)
        join['meter']=dict(measured,curve='linear_complementary',frames=join['end_frame']-join['start_frame'])
    if sources:
        from local_evidence import asset_identity
        ffmpeg,files=sources
        if (asset_identity(job['ffmpeg'])!=ffmpeg
                or any(asset_identity(path)!=identity[:-1] for path,identity in files.items())):
            raise ValueError('原曲或解码器在计量期间发生变化')
