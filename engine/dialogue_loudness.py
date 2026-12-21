"""Measure new dialogue windows and retain source media with one editable clip gain.

Only new-plan assembly calls this module. Accepted plans are never migrated or
recomputed. LKFS is an objective, while the true-peak ceiling and native clip
range constrain the attainable constant gain; no compressor or limiter is used.
"""
import copy
import json
import math
from pathlib import Path
import subprocess
from decimal import Decimal,ROUND_FLOOR


TARGET_LKFS=-16.0
VOICE_PEAK_MIN_DBTP=-3.0
TRUE_PEAK_DBTP=-2.5
NATIVE_MAX_GAIN_DB=30.0
NATIVE_MIN_GAIN_DB=-100.0
SCHEMA_VERSION=1


def native_gain_step(value):
    # Resolve's rendered gain truncates toward zero in 0.1 dB steps even when
    # its property getter echoes finer values. Round down for BOTH signs so a
    # requested attenuation is never weakened past the true-peak ceiling.
    return float(Decimal(str(round(float(value),9))).quantize(Decimal('.1'),rounding=ROUND_FLOOR))


def voice_target(receipt=None):
    """Keep the target saved with an accepted plan when its audio is read back later."""
    receipt=receipt or {}
    return (receipt.get('target_lkfs',TARGET_LKFS),
            receipt.get('voice_peak_min_dbtp',VOICE_PEAK_MIN_DBTP),
            receipt.get('true_peak_ceiling_dbtp',TRUE_PEAK_DBTP))


def voice_gain_request(measurement,has_speech,target):
    from music_gain import constant_gain

    target_lkfs,peak_floor,peak_ceiling=target
    gain=constant_gain(measurement,target_lkfs=target_lkfs,true_peak_dbtp=peak_ceiling,
                       max_boost_db=NATIVE_MAX_GAIN_DB)
    applied=gain['gain_db']
    peak=measurement.get('true_peak_dbtp')
    if has_speech and measurement.get('valid') and peak is not None:
        # The full window's true peak includes transients. Favor the ceiling
        # even when a brief spike prevents the speech from reaching its target.
        floor=peak_floor+.11-peak
        applied=min(gain['true_peak_allowed_gain_db'],NATIVE_MAX_GAIN_DB,max(applied,floor))
    if not has_speech:
        applied=min(0.,applied)
    return gain,applied


def measure_window(job,path,start,end):
    from local_evidence import asset_identity,cache_path,cached_json,save
    from music_gain import measure_file
    source=asset_identity(path)
    cache=cache_path(job,'dialogue-meter-v1',[source,asset_identity(job['ffmpeg']),start,end])
    saved=cached_json(cache)
    if isinstance(saved,dict) and isinstance(saved.get('source'),dict):
        return saved['source'],saved['routed']
    measured=measure_file(job['ffmpeg'],str(path),start_s=start,duration_s=end-start)
    routed=(measure_file(job['ffmpeg'],str(path),start_s=start,duration_s=end-start,mono_to_stereo=True)
            if measured.get('channels')==1 else measured)
    if asset_identity(path)!=source:
        raise ValueError('人声素材在计量时发生变化')
    if cache:
        save(cache,dict(source=measured,routed=routed))
    return measured,routed


def normalize_segments(job,work,segments,report,*,cues=None):
    result=copy.deepcopy(segments)
    records=[]
    for index,spec in enumerate(result):
        if not spec.get('has_audio',True):continue
        start=float(spec['source_in_s']);end=float(spec['source_out_s'])
        if not math.isfinite(start) or not math.isfinite(end) or start<0 or end<=start:
            raise ValueError('人声测量区间无效')
        path=Path(spec['path']).resolve()
        record_start=round(spec['record_start_s']*25)
        record_end=record_start+spec['record_length_frames']
        has_speech=cues is None or any(
            cue.get('source')==spec['path'] and
            cue.get('speech_start_frame',round(cue['start_s']*25))<record_end and
            cue.get('speech_end_frame',round(cue['end_s']*25))>record_start for cue in cues)
        receipt=dict(schema_version=SCHEMA_VERSION,standard='ITU-R BS.1770-4',target_lkfs=TARGET_LKFS,
                     true_peak_ceiling_dbtp=TRUE_PEAK_DBTP,voice_peak_min_dbtp=VOICE_PEAK_MIN_DBTP,
                     contains_timed_speech=has_speech,source=str(path),source_in_s=start,source_out_s=end,
                     record_start_s=spec['record_start_s'],record_length_frames=spec['record_length_frames'],
                     source_unchanged=True,dynamics_processing=False,editable_constant_gain=True,
                     native_gain_range_db=[NATIVE_MIN_GAIN_DB,NATIVE_MAX_GAIN_DB])
        try:
            stat=path.stat();receipt['source_stat']=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)
            measured,routed=measure_window(job,path,start,end)
            receipt['source_measurement']=measured
            if measured.get('channels') not in (1,2):
                receipt.update(status='unverified_channel_routing',gain_db=0.0,target_reached=False,
                               reason='源音频声道布局尚未验证到原生立体声音轨的映射，保留原声增益')
            else:
                receipt['routed_measurement']=routed
                gain,applied=voice_gain_request(routed,has_speech,voice_target())
                receipt.update(gain)
                receipt['unquantized_gain_db']=applied
                receipt['gain_db']=receipt['normalization_gain_db']=native_gain_step(applied)
                receipt['native_gain_step_db']=.1
                for source_key,final_key in [('integrated_lkfs','predicted_integrated_lkfs'),('true_peak_dbtp','predicted_true_peak_dbtp')]:
                    receipt[final_key]=routed[source_key]+receipt['gain_db'] if routed.get(source_key) is not None else None
                result_peak=receipt['predicted_true_peak_dbtp']
                receipt['target_reached']=bool(has_speech and result_peak is not None and
                                               VOICE_PEAK_MIN_DBTP<=result_peak<=TRUE_PEAK_DBTP)
                if receipt['target_reached']:
                    receipt.update(status='voice_meter_target',diagnostics=[])
                elif not has_speech:
                    receipt.update(status='no_speech_gain_preserved',diagnostics=[])
                elif routed['valid']:
                    receipt.update(status='voice_meter_limited',
                                   diagnostics=['原声区间受可用增益或可测信号限制，已优先保留真峰上限。'])
                applied=float(receipt.get('gain_db',0))
                if not math.isfinite(applied) or applied<NATIVE_MIN_GAIN_DB or applied>NATIVE_MAX_GAIN_DB:
                    receipt.update(status='native_gain_range_unavailable',gain_db=0.0,target_reached=False,
                                   reason='所需增益超出已验证的原生范围，保留原声并待复核')
                receipt['verification']='measured_source_window_and_constant_gain_prediction'
                receipt['native_route']='mono_duplicated_to_stereo_without_attenuation' if measured['channels']==1 else 'stereo_unchanged'
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as error:
            receipt.update(status='measurement_unavailable',gain_db=0.0,target_reached=False,reason=str(error))
        spec['gain_db']=float(receipt['gain_db'])
        spec['dialogue_normalization']=receipt
        records.append(dict(index=index,**receipt))
    summary=dict(schema_version=SCHEMA_VERSION,standard='ITU-R BS.1770-4',target_lkfs=TARGET_LKFS,
                 true_peak_ceiling_dbtp=TRUE_PEAK_DBTP,voice_peak_min_dbtp=VOICE_PEAK_MIN_DBTP,
                 dynamics_processing=False,source_unchanged=True,
                 scope='new_plan_dialogue_windows_only',segments=records)
    report['dialogue_loudness']=summary
    unmeasured=[r for r in records if r.get('status') in ('measurement_unavailable','unverified_channel_routing','native_gain_range_unavailable')]
    limited=[r for r in records if r['contains_timed_speech'] and not r.get('target_reached') and r not in unmeasured]
    if unmeasured:report.setdefault('warnings',[]).append(f'{len(unmeasured)}个人声区间未完成可靠响度调整，已保留原增益，请复核测量记录。')
    if limited:report.setdefault('warnings',[]).append(f'{len(limited)}个人声区间受增益或有效声长限制，未达到电平区间，已记录实际峰值。')
    destination=Path(work)/'人声响度测量.json'
    destination.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    return result


def verify_spec(spec):
    """Bind a new-plan loudness receipt to its exact unchanged source window."""
    receipt=spec.get('dialogue_normalization')
    if not receipt:return
    def check(ok,message):
        if not ok:raise ValueError(message)
    check(receipt.get('schema_version')==SCHEMA_VERSION,'人声响度记录版本未知')
    check(Path(receipt['source']).resolve()==Path(spec['path']).resolve(),'人声响度记录对应其他素材')
    check(all(abs(float(receipt[key])-float(spec[key]))<1e-8 for key in ('source_in_s','source_out_s','record_start_s')),
          '人声响度记录的素材或时间线区间已变化')
    check(receipt['record_length_frames']==spec['record_length_frames'],'人声响度记录的片段时长已变化')
    check(abs(float(receipt['gain_db'])-float(spec['gain_db']))<1e-8,'人声计划增益与测量记录不同')
    if receipt.get('source_stat'):
        stat=Path(spec['path']).stat()
        check(receipt['source_stat']==dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns),'人声素材在响度计量后已变化，请重新分析新任务')
