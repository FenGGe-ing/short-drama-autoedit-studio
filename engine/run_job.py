"""Build and verify editable Resolve timelines from a local script and camera files."""
import argparse
import errno
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter
import traceback

from music_history import checked_cues, file_key, for_job, MusicChoices
from native.markers import AUDIO_REVIEW_MESSAGE
from native.state import CancelledError, RetryableEditError, cancel_requested, check_cancel
from task_recovery import episode_directory, episode_id
from model_api import is_api, validate_target
from model_transport import episode_detail, request_progress


MUSIC_SETUP = '请在「素材与模板」的「音乐」栏选择可用的单曲、目录或索引。'
APP_DIR = Path(__file__).resolve().parents[1]


def _recording_note(edit):
    plan = (edit.get('music_plan') or {}).get('recording_plan') or {}
    if plan.get('reason') and plan.get('distinct_recordings', 0) < 2:
        return ' ' + plan['reason']
    return ''


def _music_notice(edit):
    # Coverage already excludes scripted pauses and music kept from the source.
    # A resumed job may have skipped catalog loading, so use the saved plan.
    music = edit.get('music_plan') or {}
    coverage = music.get('coverage')
    gaps = coverage.get('uncovered_frames') if isinstance(coverage, dict) else None
    missing = gaps > 0 if isinstance(gaps, int) else music.get('status') in ('limited', 'unavailable')
    return '需补配乐。' + MUSIC_SETUP if missing else ''


def write(path, data):
    from native.state import write as atomic_write
    atomic_write(path,data)


def review_summary(report, edit, receipt):
    """Describe only review markers that survived a native DRP readback."""
    issues = receipt['issue_count']
    markers = receipt['marker_count']
    if ((receipt.get('reimported') is not True and receipt.get('saved_current') is not True) or type(markers) is not int or type(issues) is not int
            or not 0 <= markers <= issues or bool(markers) != bool(issues)):
        raise ValueError('分集复核标记未通过工程回导核验。')
    total = report['script_characters']
    from local_evidence import clean
    saved = sum(len(clean(c['text'])) for c in edit['subtitles'])
    matched=report.get('mapped_characters')
    coverage = f'剧本{total}字，已上字幕{saved}字，共{len(edit["subtitles"])}条'
    if matched is not None:
        coverage += f'，源声逐字对应{matched}字'
    subtitle_evidence = report.get('subtitle_evidence')
    if subtitle_evidence:
        added=sum(len(clean(row.get('asr_text',''))) for row in subtitle_evidence.get('script_differences',[])
                  if row.get('asr_text') and not row.get('script_text'))
        if added:
            coverage += f'，含剧本外的原声口语{added}字'
        if subtitle_evidence.get('unplaced'):
            coverage += f'，{len(subtitle_evidence["unplaced"])}组台词待核对发声位置'
    elif saved != total:
        coverage += '，对白覆盖不完整'
    if markers:
        return f'{coverage}。{issues} 项待复核，已标在时间线的 {markers} 处。'
    return coverage+'。'


def _edit_suggestions(report):
    """Expose vetted alternatives without turning them into applied cuts or marker warnings."""
    choices = []
    for key in ('interior_suggestions', 'picture_suggestions'):
        for item in report.get(key, ()):
            if item.get('applied') is not False or (key == 'interior_suggestions' and not item.get('recommended')):
                continue
            path = Path(item['source']).name
            span = f'{path} {item["source_in_s"]:.3f}–{item["source_out_s"]:.3f} 秒'
            if key == 'interior_suggestions':
                left, right = item['lines']
                label = '收短走场' if item['kind'] == 'walk' else '多留两侧表演'
                choices.append(f'第{left}到{right}句之间，{label}，可试着省去 {span}。'
                               + (item.get('evidence') or item['reason']))
            else:
                before = (f'{Path(item["original_source"]).name} '
                          f'{item["original_in_s"]:.3f}–{item["original_out_s"]:.3f} 秒')
                choices.append(f'时间线 {item["record_start_s"]:.2f} 秒，第{item["line"]}句。'
                               f'保留原声，将 {before} 的画面换为 {span}。' + item['reason'])
    return ['', '备选剪法（均未应用，素材时间从原片开头起算）', *choices] if choices else []


def review_note(work, job, edit, *, audio_fields=None):
    report = json.loads((work/'planner_report.json').read_text(encoding='utf-8'))
    receipt = json.loads((work/'resolve'/'复核标记.json').read_text(encoding='utf-8'))
    message = review_summary(report, edit, receipt)
    warnings = report.get('warnings', [])
    audio_review = receipt.get('audio_review')
    if audio_review:
        message = f'{AUDIO_REVIEW_MESSAGE}。{message}'
        reasons, marker_warnings = audio_review['reasons'], audio_review['warnings']
        warnings = [*warnings,*reasons,*marker_warnings]
        if audio_fields is not None:
            audio_fields.update(audio_review_required=True,audio_review_reason=' '.join(reasons),
                                audio_review_marker_count=len(audio_review['marker_tokens']),
                                audio_review_marker_warnings=marker_warnings)
    music = edit.get('music_plan')
    if music:
        saved = checked_cues(work, edit)
        if music.get('version', 1) >= 3:
            score = json.loads((work/'resolve'/'配乐分段核对.json').read_text(encoding='utf-8-sig')) if edit.get('music_volume_keys')==1 else {}
            count = len(score.get('segments',music['cues']))
            message += f' 配乐 {len(saved)} 首，共 {count} 个片段。'
            if score.get('music_keyframes'):
                stats=score['music_keyframes']
                message += f' {stats["clips"]} 段用音量关键帧避让对白。'
            if score.get('music_note'):
                message += ' '+score['music_note']
        else:
            message += f' 配乐 {len(saved)} 段。'
        if music.get('exception'):
            message += ' '+music['exception']
        if (reason := _recording_note(edit)) and reason.strip() not in message:
            message += reason
        message += _music_notice(edit)
    isolated = work/'resolve'/'人声分离响度核对.json'
    if isolated.is_file():
        voice = json.loads(isolated.read_text(encoding='utf8'))
        if voice.get('status')!='measured':
            message += ' 隔离后同期声待核对。'
            if voice.get('reason'):
                warnings = [*warnings, voice['reason']]
    template_report=work/'resolve'/'模板核对.json'
    if template_report.is_file():
        verified_templates=json.loads(template_report.read_text(encoding='utf8'))
        if verified_templates.get('tail_label'):
            message += ' 本集尾帧：'+verified_templates['tail_label']+'。'
        elif verified_templates.get('tail_explicit') and verified_templates.get('tail_source'):
            message += ' 本集尾帧：'+Path(verified_templates['tail_source']).name+'。'
        font=verified_templates.get('font_dependency',{})
        if font.get('warning'):
            warnings=[*warnings,font['warning']]
    recovery=work/'resolve'/'音效导入核对.json'
    changes=json.loads(recovery.read_bytes())['events'] if recovery.is_file() else []
    changed={(e['original'],e['frame']) for e in changes}
    if changes:
        skipped=sum(e['action']=='skip' for e in changes)
        message+=f' 音效导入替补 {len(changes)-skipped} 处，跳过 {skipped} 处。'
        warnings=[*warnings,*(e['message'] for e in changes)]
    lines = [job['title']+' 第'+job['episode']+'集', message,
             ('分集已追加到选中的当前工程，原时间线保留；保存后已原生读回核对，另存独立工程备份。'
              if job.get('project_mode','new')=='current' else '工程已在本机达芬奇重新导入，分集时间线及可编辑字幕已核对。'),
             '工程引用所选原素材和制作记录目录内的媒体，移动工程时请一并保留。',
             '',*warnings]
    repairs = [r for r in report.get('dialogue_selection',{}).get('local_repairs',()) if r['selected']]
    if repairs:
        lines.extend(['','本集采用的局部对白修复'])
        for row in repairs:
            before, after = row['before'] or '无此处发声', row['after'] or '省去这处发声'
            lines.append(f'第{row["line"]}句  「{before}」→「{after}」  {Path(row["source"]).name}')
        for row in report.get('retained_repair_actions',()):
            lines.append(f'第{row["line"]}句前保留原片动作  {Path(row["source"]).name}')
    sound=report.get('sound_events',{})
    sound_file=work/'resolve'/'原声落点核对.json'
    if not sound_file.is_file():
        sound_file=work/'resolve'/'隔离后音效核对.json'
    post=json.loads(sound_file.read_text(encoding='utf-8')) if sound_file.is_file() else {}
    effects=[row for row in sound.get('events',()) if row['status'] in ('added','source_retained')]
    if effects or post.get('events'):
        lines.extend(['','音效落点（时码从片头起算）'])
        for row in effects:
            if (row.get('library_source'),row['record_frame']) in changed:
                continue
            name=Path(row['library_source']).stem if row.get('library_source') and row['status']=='added' else '保留同期声'
            lines.append(f'{row["record_frame"]/25:06.2f} 秒  第{row["line"]}句附近  {name}')
        labels={'added':'隔离后补入','source_retained':'隔离后原声保留','held':'等待可靠的隔离证据'}
        if post.get('reference')=='source_windows':
            lines.append('按原声判断以下落点。人声分离后的动作声请在时间线上试听。')
            labels={'added':'补入音效','source_retained':'原声已有，未叠加','held':'原声依据不足或位置冲突，未添加'}
        for row in post.get('events',()):
            if (row.get('library_source'),row['frame']) in changed:
                continue
            name=labels[row['status']]
            asset=Path(row['library_source']).stem if row.get('library_source') else ''
            lines.append(f'{row["frame"]/25:06.2f} 秒  {name}  {asset}')
    if music and music.get('sections'):
        lines.extend(['','配乐安排（从片头起算，25 帧／秒）'])
        for section in music['sections']:
            pick=section['music_cue']
            track=(Path(music['cues'][pick-1]['library_source']).stem if pick else section['music_decision'])
            name=section['label']
            if section['score_label']!=name and pick:
                name+=f'，沿用{section["score_label"]}的配乐功能'
            lines.append(f'{section["start_frame"]/25:06.2f}–{section["end_frame"]/25:06.2f} 秒  {name}  {track}')
    lines.extend(_edit_suggestions(report))
    (Path(job['output_dir'])/'剪辑核对.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    return message


def verified_file(filename, parent, suffix):
    file = Path(filename).resolve()
    if file.suffix.lower()!=suffix or file.parent!=Path(parent).resolve() or not file.is_file() or not file.stat().st_size:
        raise RuntimeError('导出文件未核实：' + str(file))
    return str(file)


def prepare(job, work, *, source_rows=None):
    from plan_receipt import load_accepted, save_accepted
    target=work/'剪辑决定.json'
    if target.is_file():
        # Resume an accepted plan verbatim. Replanning here would overwrite
        # historical edits and change music reservations on a retried task.
        edit=load_accepted(job,work)
        print('复用已有剪辑决定，继续核对工程。',flush=True)
        return edit
    selected=job.get('_selected_templates') or {}
    if type(selected.get('tail_has_audio')) is not bool:
        raise ValueError('生成新计划前尚未核实片尾是否含声音。')
    from planner import plan
    from audio_track_contract import new_plan
    try:
        edit = plan(job, work, source_rows=source_rows)
    except (RuntimeError, MemoryError, OSError, subprocess.SubprocessError) as error:
        # Only planning is replayed here, before any Resolve call. Completed
        # source evidence is retained. Invalid inputs cannot benefit from a retry.
        if isinstance(error, CancelledError) or is_api(job.get('model_profile')):
            raise
        if isinstance(error, OSError) and not (
                isinstance(error, (TimeoutError, ConnectionError))
                or error.errno in (errno.EBUSY, errno.EAGAIN, errno.EINTR)
                or getattr(error, 'winerror', None) in (32, 33)):
            raise
        check_cancel(job, work)
        print(f'第{job["episode"]}集本地分析未完成，将复用已核对的素材并以 CPU 自动重试：{error}', flush=True)
        pool=job.get('_model_pool')
        if pool:
            pool.close()
        try:
            edit = plan(dict(job, _planning_cpu=True, music_model_cpu=True), work, source_rows=source_rows)
        finally:
            # A one-episode CPU retry must not bind the next episode to that device.
            if pool:
                pool.close()
    check_cancel(job, work)
    if not edit.get('segments'):
        raise ValueError('没有可用的画面区间，请检查素材和剧本是否同一集。')
    edit=new_plan(edit,selected['tail_has_audio'])
    # Only new decisions opt in. Preserve the measured ramp decisions so
    # SFX and peak checks, and recovery on older Resolve, stay reproducible.
    if any(str((row.get('transition_out') or {}).get('id','')).startswith(('body-', 'reserve-'))
           for row in edit.get('audio',()) if row.get('music_reference')=='original'):
        edit['music_volume_keys']=1
    if selected['tail_has_audio']:
        edit['tail_gain_db']=selected['tail_audio_level']['gain_db']
    save_accepted(job,work,edit)
    return edit


def export_prepared(job, work, prepared, progress):
    from native_export import export_batch
    try:
        initial = export_batch(job, work, prepared, on_episode=progress)
    except RetryableEditError as error:
        check_cancel(job, work)
        progress('', '正在以原任务恢复保存记录并继续核验：'+str(error))
        return export_batch(job, work, prepared, on_episode=progress)

    failed = {str(row['episode']) for row in initial['episodes'] if row.get('retryable') and not row.get('cancelled')}
    if not failed or cancel_requested(job, work):
        return initial
    # Both modes save the whole project. Keep this task's completed bindings
    # in the readback set; the journal authenticates them without rebuilding.
    needed = set(failed)
    needed.update(str(row['episode']) for row in initial['episodes'] if row.get('binding'))
    retry = [entry for entry in prepared if str(entry['job']['episode']) in needed]
    progress('', '正在按原任务自动重试第 '+ '、'.join(sorted(failed,key=int)) +' 集')
    try:
        result = export_batch(job, work, retry, on_episode=progress)
    except Exception as error:
        for row in initial['episodes']:
            if str(row['episode']) in failed:
                row.update(error='自动重试未完成：'+str(error),cancelled=isinstance(error,CancelledError))
            elif str(row['episode'])==getattr(error,'source_edge_episode',None):
                # Keep the original delivery and native journal intact, but
                # never return a stale live binding as successfully verified.
                row.pop('binding',None)
                row.update(error=str(error),retryable=False)
        return initial
    updates = {str(row['episode']):row for row in result['episodes']}
    initial['episodes'] = [updates.get(str(row['episode']),row) for row in initial['episodes']]
    initial['drp'] = result.get('drp') or initial.get('drp')
    return initial


def preload_speech(job, work, episodes, publish):
    from local_evidence import gather, local_env, speech
    import os
    root=Path(job['model_root']).resolve()
    os.environ.update(local_env(root))
    evidence={}
    for episode,item in episodes.items():
        check_cancel(job,work)
        episode_work=episode_directory(work, item['episode'])
        if item.get('media_error') or str(episode) in job.get('_append_existing',{}) or (episode_work/'剪辑决定.json').is_file():
            continue
        try:
            subjob=dict(job,media=item['media'])
            if 'media_files' in item:
                subjob['media_files']=item['media_files']
            evidence[episode]=gather(subjob,episode_work)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            print(f'第{episode}集预读取未完成，将单独核对：{exc}',flush=True)
    gathered=[row for rows in evidence.values() for row in rows]
    if gathered:
        publish('running',12,f'正在识别 {len(evidence)} 集的对白及词时码，共 {len(gathered)} 条源片')
        try:
            from score_speech import edit_options
            speech(gathered,root,force_cpu=job.get('_planning_cpu',False),**edit_options(job,work))
        except CancelledError:
            raise
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            print(f'批量对白分析中断，分集继续使用已完成的证据：{exc}',flush=True)
    return evidence


def _episode_job(job, item):
    """Build the same source scope for resuming a plan and creating one."""
    ep = episode_id(item['episode'])
    subjob = dict(job, episode=ep, media=item['media'], require_episode_heading=True,
                  output_dir=str(Path(job['output_dir']) / f'第{ep}集'))
    subjob.pop('episodes')
    if 'media_files' in item:
        subjob['media_files'] = item['media_files']
    subjob['_picture_fixes'] = [fix for fix in job.get('picture_fixes', []) if fix['episode'] == int(ep)]
    return subjob


def _reserve_music(choices, used, episode, edit):
    # Finish all fallible checks before admitting a plan to the export queue.
    paths = {file_key(a['library_source']) for a in edit['audio'] if a.get('library_source')}
    choices.reserve(episode, edit)
    used.update(paths)


def _needs_planning(job, work):
    if not job.get('episodes'):
        return not (work/'剪辑决定.json').is_file()
    return any(not item.get('media_error') and episode_id(item['episode']) not in job.get('_append_existing', {})
               and not (episode_directory(work, item['episode'])/'剪辑决定.json').is_file()
               for item in job['episodes'])


def batch(job, work, state, history=None):
    numbers=[str(item['episode']) for item in job['episodes']]
    if not numbers or any(not re.fullmatch(r'[0-9]+',n) or int(n)<=0 for n in numbers):
        raise ValueError('分集列表必须包含正整数集号。')
    if len({int(n) for n in numbers})!=len(numbers):
        raise ValueError('分集列表包含重复集号，请核对后再提交。')
    items = {episode_id(item['episode']): item for item in job['episodes']}
    rows = {ep: dict(episode=ep,state='queued',message='等待处理') for ep in items}
    root = Path(job['output_dir'])
    prepared = []
    used = set()
    choices = history or MusicChoices()
    shared = None
    from local_evidence import ModelPool
    from plan_receipt import load_accepted
    from music_score import BatchMusicPool
    model_pool=ModelPool(work)
    music_pool=BatchMusicPool() if len(numbers)>1 else None
    started=perf_counter()
    timings={}
    reused=[]
    def publish(status, progress, message):
        state(status, progress, message, episodes=list(rows.values()), drp=shared)
    try:
        publish('running',6,'正在核对各集的源文件和可复用的语音证据')
        accepted = {}
        pending = {}
        # Reserve saved plans in both directions before planning a missing
        # earlier episode. A bad plan stays on disk and cannot reach Resolve.
        for ep, item in items.items():
            check_cancel(job, work)
            if ep in job.get('_append_existing', {}) or item.get('media_error'):
                continue
            directory = episode_directory(work, item['episode'])
            if not (directory / '剪辑决定.json').is_file():
                pending[ep] = item
                continue
            try:
                saved = load_accepted(_episode_job(job, item), directory)
                _reserve_music(choices, used, ep, saved)
                accepted[ep] = saved
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
                rows[ep].update(state='failed', message=f'无法复用第{ep}集剪辑决定，原文件已保留。{exc}'[:600])
        evidence = preload_speech(job, work, pending, publish) if pending else {}
        picture_sources=[row for episode_rows in evidence.values() for row in episode_rows]
        observed={Path(row['path']).resolve() for row in picture_sources}
        needed_fixes = [fix for fix in job.get('picture_fixes', []) if str(fix['episode']) in pending]
        missing_pictures = []
        if needed_fixes:
            for fix in needed_fixes:
                path = (Path(job['picture_root']) / fix['source']['path']).resolve()
                if path not in observed:
                    missing_pictures.append(str(path))
                    observed.add(path)
        if missing_pictures:
            from local_evidence import gather
            picture_sources.extend(gather(dict(job,media=job['picture_root'],media_files=missing_pictures),work))
        timings['共同读取素材与语音分析']=round(perf_counter()-started,3)
        for index, (ep, item) in enumerate(items.items()):
            if rows[ep]['state']=='failed':
                continue
            if cancel_requested(job,work):
                rows[ep].update(state='cancelled',message='已取消，未继续写入工程')
                continue
            if str(ep) in job.get('_append_existing',{}):
                rows[ep].update(state='skipped',message='已有本集时间线，已跳过并保留全部版本',
                                existing=job['_append_existing'][str(ep)])
                continue
            if item.get('media_error'):
                rows[ep].update(state='failed',message=item['media_error'])
                continue
            dest = root/f'第{ep}集'
            directory = episode_directory(work, item['episode'])
            subjob = _episode_job(job, item)
            # An external model may see only the episodes in this job.
            subjob['_script_scope']=tuple(map(str,rows))
            if music_pool is not None:
                subjob['_batch_music_pool']=music_pool
            if ep not in accepted:
                choices.configure(subjob, used)
            if subjob['_picture_fixes']:
                subjob['_picture_fix_sources']=picture_sources
            # A recurring clue may use the same sound in different episodes.
            # Deduplication is bound to the actual source audio and event time.
            subjob['sfx_candidates'] = job.get('sfx_candidates', [])
            row = rows[ep]
            row.update(state='running', message='正在核对剧本、画面和剪辑点')
            percent = 15+int(43*index/len(rows))
            publish('running', percent, f'第{ep}集正在准备剪辑（{index+1}/{len(rows)}）')
            episode_started=perf_counter()
            try:
                # This task owns these per-episode paths. Accepted plans stay
                # immutable; a retry must reach their recovery checks.
                dest.mkdir(exist_ok=True)
                directory.mkdir(parents=True,exist_ok=True)
                source_rows=evidence.get(ep)
                if ep in accepted:
                    reused.append(ep)
                    edit = accepted.pop(ep)
                    print(f'第{ep}集已核对已有剪辑决定，继续核对工程。', flush=True)
                else:
                    if not source_rows or any('units' not in source for source in source_rows):
                        model_pool.close()
                    # The empty pool binds only when the first model request is sent.
                    # A speech retry can finish without a server, then reuse one host.
                    subjob['_model_pool']=model_pool
                    def api_update(message, finished):
                        row['message'] = message
                        if finished:
                            row['model_detail'] = episode_detail(directory, subjob['model_profile'])
                        publish('running', percent, f'第{ep}集 · {message}')

                    with request_progress(api_update):
                        edit = prepare(subjob,directory,source_rows=source_rows)
                    _reserve_music(choices, used, ep, edit)
                subjob.pop('_model_pool',None)
                subjob.pop('_picture_fix_sources',None)
                subjob.pop('_batch_music_pool',None)
                subjob.pop('_previous_music_paths',None)
                prepared.append(dict(job=subjob,work=directory,plan=edit))
                if job.get('plan_only'):
                    row.update(state='completed', message='剪辑决定已保存。' + _recording_note(edit) + _music_notice(edit))
                else:
                    row.update(state='ready', message='剪辑决定已保存，等待写入工程')
            except Exception as exc:
                traceback.print_exc()
                row.update(state='cancelled' if isinstance(exc,CancelledError) else 'failed',message=str(exc)[:600])
            finally:
                timings[f'第{ep}集规划']=round(perf_counter()-episode_started,3)
                if is_api(subjob.get('model_profile')):
                    detail=episode_detail(directory,subjob['model_profile'])
                    if ep in reused:
                        detail='复用已保存的剪辑决定 · '+detail
                    row['model_detail']=detail
                    print(f'第{ep}集 · {detail}',flush=True)
        model_pool.close()
        if prepared and not job.get('plan_only'):
            check_cancel(job,work)
            native_started=perf_counter()
            transitions = 0
            def progress(ep, message):
                nonlocal transitions
                ep = str(ep)
                if ep in rows:
                    for other in rows.values():
                        if other['episode']!=ep and other['state']=='running':
                            other.update(state='ready',message='等待下一步核对')
                    rows[ep].update(state='ready' if message=='分集时间线已保存并核对' else 'running',message=message)
                    transitions += 1
                fraction = min(1, transitions/(2*len(prepared)))
                publish('running',62+int(36*fraction),f'第{ep}集 · {message}' if ep in rows else message)
            publish('running',62,'正在向当前工程追加分集' if job.get('project_mode')=='current' else '正在建立多集达芬奇工程')
            result = export_prepared(job,work,prepared,progress)
            timings['写入与重新打开工程核验']=round(perf_counter()-native_started,3)
            if result.get('drp'):
                shared = verified_file(result['drp'], root, '.drp')
            returned = {str(item['episode']):item for item in result['episodes']}
            for entry in prepared:
                sj=entry['job']; ep=sj['episode']; row=rows[ep]
                item=returned.get(ep,{})
                try:
                    if item.get('skipped'):
                        row.update(state='skipped',message=item.get('message','已有本集时间线，已跳过'),existing=item.get('existing',[]))
                        continue
                    if item.get('cancelled'):
                        row.update(state='cancelled',message=item.get('error','已取消，未继续写入工程'))
                        continue
                    if item.get('error') or not shared or not item.get('binding'):
                        raise ValueError(item.get('error') or '未取得本集已保存的时间线')
                    audio_fields = {}
                    msg = review_note(entry['work'],sj,entry['plan'],audio_fields=audio_fields)
                    if history:
                        history.confirm(ep, entry['work'], entry['plan'], item['binding'])
                    row.update(state='completed',binding=item['binding'],message=msg,**audio_fields)
                    if audio_fields:
                        print(f'第{ep}集 · {msg}',flush=True)
                except Exception as exc:
                    row.update(state='failed',message=str(exc)[:600])
    except Exception as exc:
        traceback.print_exc()
        for row in rows.values():
            if row['state'] not in ('failed','completed','skipped','cancelled'):
                row.update(state='cancelled' if isinstance(exc,CancelledError) else 'failed',message=str(exc)[:600])
    finally:
        model_pool.close()
        timings['整批执行']=round(perf_counter()-started,3)
        write(work/'阶段耗时.json',timings)
        # Keep the original planning time distinguishable from an export retry.
        # The existing latest-only receipt remains compatible with old readers.
        try:
            from datetime import datetime
            sample=dict(finished=datetime.now().astimezone().isoformat(timespec='seconds'),
                        plan_only=bool(job.get('plan_only')),reused_episodes=reused,timings_s=timings,
                        states={ep:row['state'] for ep,row in rows.items()})
            with (work/'阶段耗时历史.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(sample,ensure_ascii=False)+'\n')
        except OSError as error:
            print(f'本次阶段耗时已保存，追加历史记录失败：{error}',flush=True)
    count = sum(r['state']=='completed' for r in rows.values())
    skipped=sum(r['state']=='skipped' for r in rows.values())
    status = 'completed' if count+skipped==len(rows) else ('partial' if count or skipped else
             'cancelled' if any(r['state']=='cancelled' for r in rows.values()) else 'failed')
    artifact='剪辑决定' if job.get('plan_only') else '时间线'
    caption = f'已保存 {count}/{len(rows)} 集{artifact}。' + (f'已有 {skipped} 集已跳过。' if skipped else '')
    missing_music = sum(1 for entry in prepared if rows[entry['job']['episode']]['state']=='completed'
                        and _music_notice(entry['plan']))
    if missing_music:
        caption += f'其中 {missing_music} 集需补配乐。' + MUSIC_SETUP
    audio_reviews = [row for row in rows.values() if row['state']=='completed' and row.get('audio_review_required')]
    if audio_reviews:
        caption += f'其中 {len(audio_reviews)} 集{AUDIO_REVIEW_MESSAGE}。'
    if shared and count:
        caption+=('已追加到当前工程并保存独立备份。' if job.get('project_mode')=='current' else '共享工程已回导核对。')
    elif shared:
        caption+='已保留工程备份，分集完成状态以核验结果为准。'
    details=[f"第{r['episode']}集　{r['message']}"+('　'+r['model_detail'] if r.get('model_detail') else '')
             for r in rows.values()]
    (root/'分集剪辑核对.txt').write_text('\n'.join([caption, *details]),encoding='utf-8-sig')
    publish(status,100,caption)
    return 0 if status=='completed' else 1


def main(work):
    """Standalone entrypoint. The desktop launcher already holds this lock."""
    from task_recovery import own_worker
    with own_worker(work):
        return run_owned(work)


def run_owned(work):
    job = json.loads((work/'job.json').read_text(encoding='utf-8-sig'))
    job['_cancel_file']=str(work/'cancel.requested')
    def state(value, progress, message, **extra):
        status=dict(id=job['id'], state=value, progress=progress, message=message, **extra)
        write(work/'status.json',status)
        if job.get('status_file'):
            write(Path(job['status_file']),status)
        print(message, flush=True)
    try:
        check_cancel(job,work)
        state('running', 5, '正在检查本地素材、模型和达芬奇组件')
        for key in ('script','ffmpeg','ffprobe'):
            if not Path(job[key]).is_file():
                raise FileNotFoundError(f'本机文件缺失：{job[key]}')
        for key in ('model_root','resolve_home','plugin_scripts'):
            if key=='resolve_home' and job.get('plan_only'):
                continue
            if not Path(job[key]).is_dir():
                raise FileNotFoundError(f'本机组件缺失：{job[key]}')
        mode=job.get('project_mode','new')
        if mode not in ('new','current'):
            raise ValueError('工程模式无效')
        if mode=='current':
            from native_export import resolve_lock,sdk
            from append_project import preflight, RESUMABLE_PHASES
            numbers=[episode_id(item['episode']) for item in job.get('episodes',[])] or [episode_id(job['episode'])]
            with resolve_lock(),sdk(job) as app:
                inspection=preflight(app,job,numbers)
            existing=inspection['requested_existing']
            # Same-task completed receipts are verified and reused by the native
            # append journal; a new task must skip existing episodes entirely.
            journal=work/'resolve'/'当前工程追加记录.json'
            completed={}
            if journal.is_file():
                saved=json.loads(journal.read_text(encoding='utf-8'))
                if saved.get('task_id')==job['id'] and saved.get('project_uid')==job['target_project_uid']:
                    completed={ep:row for ep,row in saved.get('episodes',{}).items() if row.get('phase') in RESUMABLE_PHASES}
            job['_append_existing']={ep:rows for ep,rows in existing.items() if ep not in completed}
            if len(job['_append_existing'])==len(set(numbers)):
                if not job.get('episodes'):
                    raise ValueError('所选集数均已有时间线，已保留原工程；请选择尚未制作的后续分集')
                write(work/'追加预检.json',inspection)
                return batch(job,work,state)
            write(work/'追加预检.json',inspection)
        from native import scaling, templates
        scaling.new_report(job)
        inputs=work/'模板输入'
        inputs.mkdir(exist_ok=True)
        job['_selected_templates']=templates.prepare(job,inputs)
        if _needs_planning(job,work):
            validate_target(job.get('model_profile'))
            from local_evidence import file_state
            job['_script_state'] = file_state(job['script'])
            configure_libraries(job)
        else:
            job.update(music_candidates=[],sfx_candidates=[])
            print('本次仅恢复已保存的决定，跳过声音库扫描和语音预读取。', flush=True)
        with for_job(job, work) as history:
            if job.get('episodes'):
                return batch(job, work, state, history)
            state('running', 12, '正在本地识别对白、核对剧本和选择画面')
            history.configure(job)
            with request_progress(lambda text, finished: state('running', 12, text)):
                edit = prepare(job, work)
            check_cancel(job,work)
            if job.get('plan_only'):
                state('completed', 100, '剪辑决定已保存。' + _recording_note(edit) + _music_notice(edit), episode=job['episode'])
                return 0
            state('running', 68, '正在保存达芬奇工程并核对分集时间线')
            from native_export import export
            try:
                result = export(job, work, edit)
            except RetryableEditError as error:
                check_cancel(job, work)
                state('running', 70, '正在按原任务自动重试保存和核验：'+str(error))
                result = export(job, work, edit)
            drp = verified_file(result['drp'],job['output_dir'],'.drp')
            audio_fields = {}
            message = review_note(work, job, edit, audio_fields=audio_fields)
            history.confirm(job['episode'], work, edit, result['binding'])
            state('completed', 100, message, drp=drp,episode=job['episode'],binding=result['binding'],**audio_fields)
    except Exception as exc:
        traceback.print_exc()
        state('cancelled' if isinstance(exc,CancelledError) else 'failed', 0, str(exc)[:700] or '任务失败，请查看本地运行记录。')
        return 1
    return 0


def configure_libraries(job, *, include_music=True, include_sfx=True, app_dir=None):
    from sound_library import apply_libraries, apply_virtual_library, default_music_candidates, default_sfx_candidates

    # A separate runtime installation can serve several portable workbenches.
    # Each workbench owns its own virtual library, independently of sound_root.
    app_dir = Path(app_dir).resolve() if app_dir is not None else APP_DIR
    roles = tuple(role for role, enabled in (('music', include_music), ('sfx', include_sfx)) if enabled)
    job.update(music_candidates=[], sfx_candidates=[], _library_sources={})
    for key in ('_sfx_index', '_virtual_audio', '_library_warnings'):
        job.pop(key, None)
    for role in roles:
        # Decide independently. An unavailable role must neither mask a usable
        # manual source nor weaken the identity checks for the other role.
        selected = apply_virtual_library(job, app_dir, role)
        if selected:
            job['_library_sources'][role] = 'virtual'
            continue
        label = '音乐' if role == 'music' else '音效'
        manual = bool(job.get(role + '_file'))
        if selected is False:
            target = '手动指定的来源' if manual else '默认素材库'
            print(f'虚拟素材库没有可用的{label}，改用{target}。', flush=True)
        if manual:
            apply_libraries(job, roles=(role,))
            job['_library_sources'][role] = 'manual'
            if role == 'music' and not job.get('music_file') and not job['music_candidates']:
                print('所选音乐库中未找到可用音乐。' + MUSIC_SETUP, flush=True)
            continue
        job['_library_sources'][role] = 'automatic'
        root = Path(job['sound_root'])
        if role == 'music':
            job['music_candidates'] = default_music_candidates(root)
            if not job['music_candidates']:
                print('本机总库和随包目录中均未找到可用音乐。' + MUSIC_SETUP, flush=True)
        else:
            job['sfx_candidates'] = default_sfx_candidates(root, job, app_dir=app_dir)
            if not job['sfx_candidates']:
                print('未找到默认音效素材。请在「素材与模板」的「音效」栏选择可用的音效库或索引。', flush=True)
        if selected is False and not job[role + '_candidates']:
            job.setdefault('_library_warnings', {})[role] = (
                f'虚拟素材库和默认素材库均未找到可用的{label}。请在「素材与模板」中核对变化或手动指定{label}。')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    raise SystemExit(main(parser.parse_args().work.resolve()))
