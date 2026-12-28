"""Run and verify audio-only edits on duplicates of selected Resolve timelines."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

# This script is launched directly by the desktop bridge. native.isolated_audio
# imports native.clips, which needs resolve_edit before sdk() is entered.
APP=Path(__file__).resolve().parents[1]
SCRIPTS=APP/'engine'/'resolve_components'/'scripts'
sys.path[:0]=[str(APP),str(SCRIPTS)]

from native.state import CancelledError, check, check_cancel, read, write
from native.isolated_audio import IsolatedAudioRecoveryError
from native_export import resolve_lock, sdk
from score_progress import window_progress


SFX_SETUP='未找到可用音效，请在「素材与模板」的「音效」栏选择音效目录或总库索引'


class Progress:
    def __init__(self,work,request):
        self.work=work
        self.index=None
        identifiers=request.get('timeline_ids',[request.get('timeline_id')])
        self.timeline_ids=identifiers if isinstance(identifiers,list) else []
        names=request.get('timeline_names')
        names=names if isinstance(names,dict) else {}
        self.items=[dict(source_timeline_id=ident,source_timeline_name=names.get(ident,'') if isinstance(ident,str) else '',
                         state='queued',error=None,result=None) for ident in self.timeline_ids]
        self.data=dict(job_id=request['job_id'],project_id=request['project_id'],timeline_ids=self.timeline_ids,
                       include_music=request.get('include_music',True),include_sfx=request.get('include_sfx',True),
                       state='running',progress=0,items=self.items)
        if len(self.items)==1:
            self.data['source_timeline_id']=self.timeline_ids[0]

    def start_item(self,index):
        self.index=index
        self.started=time.monotonic()
        self.items[index].update(state='running',started_at_ms=time.time_ns()//1_000_000)

    def finish_item(self,**fields):
        item=self.items[self.index]
        item.pop('started_at_ms',None)
        item.update(elapsed_seconds=round(time.monotonic()-self.started,3),**fields)

    def window(self,phase,done,total):
        if self.index is None or self.items[self.index]['state']!='running' or self.data.get('stage')!='planning':
            return
        check_cancel({},self.work)
        phases=[role for role in ('sfx','music') if self.data['include_'+role]]
        if phase not in phases:
            return
        previous=self.data.get('window_progress')
        if previous:
            if phases.index(phase)<phases.index(previous['phase']):
                return
            if phase==previous['phase'] and total==previous['total'] and done<=previous['done']:
                return
        # The model pass occupies 45..69 of this item. Only completed windows
        # advance their phase. Leave 70 for verified preparation of the write.
        percentage=45+24*(phases.index(phase)*total+done)//(len(phases)*total)
        label='音效' if phase=='sfx' else '配乐'
        window=dict(phase=phase,done=done,total=total)
        if done<total:
            window['started_at_ms']=time.time_ns()//1_000_000
            message=f'{label}分析 · 正在处理第 {done+1} / {total} 组，已完成 {done} 组'
        else:
            message=f'{label}分析 · 已完成 {total} / {total} 组'
            if phase==phases[-1]:
                message += ' · 正在选曲并核对混音' if phase=='music' else ' · 正在核对音效与原声'
        try:
            self.publish('planning',message,percentage,window_progress=window)
        except OSError as error:
            # A transient status write failure must not cause a model retry.
            print(f'本次分组进度暂未写入 · {error}',file=sys.stderr,flush=True)

    def publish(self,stage,message,percentage=None,**fields):
        if stage!='planning':
            self.data.pop('window_progress',None)
        self.data.update(stage=stage,message=message,**fields)
        if percentage is not None:
            if self.index is not None:
                percentage=min(99,round((100*self.index+percentage)/len(self.items)))
            self.data['progress']=max(self.data['progress'],percentage)
        if self.index is not None and len(self.items)>1:
            item=self.items[self.index]
            name=item['source_timeline_name'] or item['source_timeline_id']
            message=f'{self.index+1}/{len(self.items)} {name} · {message}'
            self.data['message']=message
        if self.index is not None:
            message+=f' · 本条已用 {int(time.monotonic()-self.started)} 秒'
        print(message,flush=True)
        write(self.work/'status.json',self.data)


def edit_label(include_music,include_sfx):
    return '配乐音效' if include_music and include_sfx else '配乐' if include_music else '音效'


def build_job(request):
    from edit_job import bundled_model_profile,profile_from_file

    home=Path(request['installation']).resolve(strict=True)
    source=Path(request['resolve_home']).resolve(strict=True)
    cache=Path(request.get('cache_root') or APP/'数据'/'证据').resolve()
    mode=request.get('analysis_mode','balanced')
    check(mode in ('balanced','thorough','ultra'),'请重新选择分析模式')
    check(mode!='ultra' or request.get('model_api') is not None,'超精细模式仅用于外接模型')
    if request.get('model_api') is not None:
        from model_api import checked_profile
        profile=checked_profile(request['model_api'])
    else:
        profile=(profile_from_file(request['model_profile_file']) if request.get('model_profile_file')
                 else bundled_model_profile(home))
        check(profile and re.search(r'qwen[ _-]*4(?:\D|$)',Path(profile['model']).name,re.I),
              '自动配乐音效需要配置好的 Qwen4 决策模型')
    job=dict(id=request['job_id'],resolve_home=str(source),plugin_scripts=str(SCRIPTS),model_profile=profile,
             analysis_mode=mode,
             evidence_cache=str(cache/'source-v1'),model_root=str(home/'autoedit'),sound_root=str(home/'sounds'),
             ffmpeg=str(home/'runtime'/'ffmpeg.exe'),ffprobe=str(home/'runtime'/'ffprobe.exe'),_score_workspace=True)
    if request.get('include_music',True) and request.get('script') and request.get('script_sha256'):
        job.update(_score_script=request['script'],_score_script_sha256=request['script_sha256'])
    if request.get('model_profile_file') and not request.get('model_api'):
        job['model_profile_file']=request['model_profile_file']
    from model_policy import configure_job
    configure_job(job)
    for tool in ('ffmpeg','ffprobe'):
        check(Path(job[tool]).is_file(),f'离线音频组件缺少 {tool}')
    for key,flag in (('music_file','include_music'),('sfx_file','include_sfx')):
        if request.get(flag,True) and request.get(key):
            job[key]=request[key]
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['XIAOZHI_MODEL_CACHE']=str(cache.parent/'模型缓存')
    from run_job import configure_libraries
    configure_libraries(job, include_music=request.get('include_music', True),
                        include_sfx=request.get('include_sfx', True), app_dir=APP)
    return job


@contextmanager
def resolve_session(job,work,*,allow_cancel=True):
    announced=False
    with ExitStack() as stack:
        while True:
            if allow_cancel:
                check_cancel(job,work)
            try:
                stack.enter_context(resolve_lock())
                break
            except RuntimeError as error:
                if str(error)!='另一项自动剪辑正在使用达芬奇':
                    raise
                if not announced:
                    print('等待剪辑或字幕任务释放达芬奇写入锁',flush=True)
                    announced=True
                time.sleep(.25)
        yield stack.enter_context(sdk(job))


def context(installation,resolve_home):
    from score_timeline import timelines
    job=dict(resolve_home=str(resolve_home),plugin_scripts=str(SCRIPTS))
    with resolve_lock(),sdk(job) as app:
        project=app.GetProjectManager().GetCurrentProject()
        if not project:
            return dict(project_id=None,project_name=None,current_timeline=None,timelines=[])
        current=project.GetCurrentTimeline()
        return dict(project_id=project.GetUniqueId(),project_name=project.GetName(),
                    current_timeline=current.GetUniqueId() if current else None,
                    timelines=[dict(id=item.GetUniqueId(),name=item.GetName()) for item in timelines(project)])


def _timeline_id(timeline):
    return timeline.GetUniqueId() if timeline else None


def _require_current(project,expected,message):
    from score_timeline import UnsafeScoreEdit

    if _timeline_id(project.GetCurrentTimeline())!=expected:
        raise UnsafeScoreEdit(message)


def _select_timeline(project,target,expected,message,*,manager):
    """Allow Resolve to finish our selection, never select over a third timeline."""
    from score_timeline import UnsafeScoreEdit,project_timeline
    project_id=project.GetUniqueId()
    project_timeline(manager,project_id)
    _require_current(project,expected,'达芬奇已切换时间线，已暂停配乐音效任务')
    target_id=_timeline_id(target)
    if not target_id:
        raise UnsafeScoreEdit(message+'，目标时间线身份不可用')
    if expected==target_id:
        return
    if project.IsRenderingInProgress() or not project.SetCurrentTimeline(target):
        raise UnsafeScoreEdit(message)
    deadline=time.monotonic()+3.
    consecutive=0
    while True:
        project_timeline(manager,project_id)
        current=_timeline_id(project.GetCurrentTimeline())
        if current not in (None,'',expected,target_id) or project.IsRenderingInProgress():
            raise UnsafeScoreEdit('达芬奇已切换时间线或开始渲染，已暂停配乐音效任务')
        consecutive=consecutive+1 if current==target_id else 0
        if consecutive>=2:
            return
        if time.monotonic()>=deadline:
            raise UnsafeScoreEdit(message+'，达芬奇未稳定返回目标时间线，未重复切换')
        time.sleep(.05)


def _restore_selection(manager,project,candidate,owned):
    from score_timeline import UnsafeScoreEdit

    active=manager.GetCurrentProject()
    if active and active.GetUniqueId()==project.GetUniqueId() and candidate:
        current=project.GetCurrentTimeline()
        if current and current.GetUniqueId() in owned and current.GetUniqueId()!=candidate.GetUniqueId():
            _select_timeline(project,candidate,current.GetUniqueId(),
                             '工作副本已保留，无法恢复之前打开的时间线',manager=manager)


def _fade_review(rows):
    fade_issues=[]
    for row in rows:
        if 'fade_review' not in row:
            continue
        review=row['fade_review']
        wanted,actual=review['requested'],review['observed']
        outgoing=actual['fade_out']!=wanted['fade_out']
        frame=row['at']+(row['duration']-wanted['fade_out'] if outgoing else 0)
        note=(f"A{row['track']} {Path(row['path']).name}，淡入和淡出计划为 "
              f"{wanted['fade_in']}、{wanted['fade_out']} 帧，实际为 "
              f"{actual['fade_in']}、{actual['fade_out']} 帧。请试听交接处。")
        fade_issues.append(dict(frame=frame,title=row['role']+'淡化',note=note))
        row['spec']['native_fade_review']=dict(review,track=row['track'],frame=frame,
                                               timeline_fps=row['timeline_fps'])
    if fade_issues:
        return dict(reason=f'{len(fade_issues)} 处淡化短于计划，已保留可编辑片段',review_issues=fade_issues)


class EditCopy:
    def __init__(self,request,progress,job,*,work=None,library_index=None):
        self.progress,self.job=progress,job
        self.work=work if work is not None else progress.work
        self.job_id=request.get('job_id')
        self.library_index=library_index
        self.source_id=request['timeline_id']
        names=request.get('timeline_names')
        self.expected_name=names.get(self.source_id) if isinstance(names,dict) else None
        self.project_id=request['project_id']
        self.include_music=request.get('include_music',True)
        self.include_sfx=request.get('include_sfx',True)
        self.label=edit_label(self.include_music,self.include_sfx)
        self.source_name=''
        self.draft_id=None
        self.saved=False
        self.removed=set()
        self.added=set()
        self.written={}
        self.isolation={}
        self.enabled=set()
        self.created=set()
        self.review_markers={}
        self.audio_review_receipt=None
        self.import_events=[]
        self.curve_pending=False
        self.curve_transfer=None
        self.curve_rows=None

    def register(self,phase,*,result=None):
        entry=dict(state=phase,job_id=self.job_id,project_id=self.project_id,
              source_timeline_id=self.source_id,timeline_id=self.draft_id,
              timeline_name=self.final_name if phase in ('saving','completed') else self.draft_name)
        if self.curve_transfer:
            entry['music_curve_transfer']=self.curve_transfer
        if phase=='completed':
            entry.update(result=result,source_timeline_name=self.source_name)
        write(self.work/'副本记录.json',entry)

    def cancel(self):
        check_cancel(self.job,self.work)

    def active_guard(self,manager,*,permit_cancel=True):
        from score_timeline import project_timeline
        if permit_cancel:
            self.cancel()
        project=project_timeline(manager,self.project_id)
        _require_current(project,self.draft_id,'工作副本已切换，已暂停达芬奇写入')

    def prepare(self,library):
        from score_timeline import (UnsafeScoreEdit,classify,compare_copy,fingerprint,inspect,name_copy,
                                    project_timeline,timelines)
        from score_evidence import reference_needs
        from score_reference import capture

        with resolve_session(self.job,self.work) as app:
            manager=app.GetProjectManager()
            project,source=project_timeline(manager,self.project_id,self.source_id)
            self.source_name=source.GetName()
            if self.expected_name and self.expected_name!=self.source_name:
                raise UnsafeScoreEdit('所选时间线已改名，请刷新时间线后重新选择')
            self.script_sources={}
            if self.include_music and self.job.get('_score_script'):
                from episode_context import selected_timelines
                self.script_sources=selected_timelines(project,self.progress.timeline_ids,self.source_name)
            if project.IsRenderingInProgress():
                raise UnsafeScoreEdit('达芬奇正在渲染，请完成渲染后重试')
            previous=project.GetCurrentTimeline()
            self.entry_timeline_id=_timeline_id(previous)
            roles=dict(include_music=self.include_music,include_sfx=self.include_sfx,library_index=self.library_index)
            interrupted=False
            try:
                _select_timeline(project,source,self.entry_timeline_id,'无法打开所选源时间线',manager=manager)
                original,_=inspect(project,source)
                self.original_fingerprint=fingerprint(original)
                classify(original,*library,**roles)
                self.final_name=name_copy(project,source,label=self.label)
                self.draft_name=self.final_name+'_处理中'
                self.cancel()
                existing={check(t.GetUniqueId(),'无法核对已有时间线身份') for t in timelines(project)}
                project,source=project_timeline(manager,self.project_id,self.source_id)
                _require_current(project,self.source_id,'达芬奇已切换时间线，请刷新后重试')
                if source.GetName()!=self.source_name:
                    raise UnsafeScoreEdit('复制前所选时间线已改名，请刷新时间线后重新选择')
                draft=source.DuplicateTimeline(self.draft_name)
                check(draft,'达芬奇无法复制所选时间线')
                draft_id=draft.GetUniqueId()
                if not draft_id or draft_id==self.source_id or draft_id in existing:
                    raise UnsafeScoreEdit('达芬奇未返回新的工作副本身份，已保留原有时间线')
                self.draft_id=draft_id
                self.register('preparing')
                project_timeline(manager,self.project_id)
                current=_timeline_id(project.GetCurrentTimeline())
                if current not in (self.source_id,self.draft_id):
                    raise UnsafeScoreEdit('达芬奇已切换时间线，暂未处理副本')
                _select_timeline(project,draft,current,'无法打开配乐音效工作副本',manager=manager)
                self.active_guard(manager,permit_cancel=False)
                self.baseline,_=inspect(project,draft)
                compare_copy(original,self.baseline)
                self.draft_fingerprint=fingerprint(self.baseline)
                self.selection=classify(self.baseline,*library,**roles)
                needs=reference_needs(self.baseline,self.selection)
                # The page session checks the live timeline itself. A second
                # immediate SDK read during a transition can return no handle.
                guard=lambda:project_timeline(manager,self.project_id)
                references=capture(app,project,draft,self.work,self.baseline,self.selection,needs,guard,self.cancel,
                                   ffprobe=self.job['ffprobe'],draft_id=self.draft_id)
                # Music-only edits keep existing effects too. They belong in
                # the peak check, never in the reference used to meter speech.
                if self.selection['retained_mix']:
                    mix_work=self.work/'保留混音'
                    mix_work.mkdir()
                    mix_only=dict(self.selection,source=self.selection['retained_mix'],tail=[])
                    retained=capture(app,project,draft,mix_work,self.baseline,mix_only,
                                     dict(video=[],audio=True),guard,self.cancel,draft_id=self.draft_id)
                    references['retained_mix']=retained['audio']
                    check(references['retained_mix'],'无法核实保留音轨的实际混音')
                self.active_guard(manager,permit_cancel=False)
                state,_=inspect(project,draft)
                if draft.GetName()!=self.draft_name or fingerprint(state)!=self.draft_fingerprint:
                    raise UnsafeScoreEdit('生成参考期间工作副本有未预期的变化，已保留副本')
                self.register('planning')
                return references
            except (IsolatedAudioRecoveryError,UnsafeScoreEdit):
                interrupted=bool(self.draft_id)
                raise
            finally:
                if not interrupted:
                    _restore_selection(manager,project,previous,{self.source_id,self.draft_id})

    def verify_source(self,manager,project,source,expected,message):
        from score_timeline import UnsafeScoreEdit,fingerprint,inspect,project_timeline

        project_timeline(manager,self.project_id)
        _select_timeline(project,source,expected,'无法定位所选源时间线',manager=manager)
        if source.GetName()!=self.source_name:
            raise UnsafeScoreEdit('源时间线已改名，请重新核对集数')
        if fingerprint(inspect(project,source)[0])!=self.original_fingerprint:
            raise UnsafeScoreEdit(message)
        project_timeline(manager,self.project_id)

    def _append_audio(self,manager,draft,pool,source,row,facts,guard):
        """Record a freshly inserted clip even if a later property write raises."""
        from native import clips
        from score_timeline import written_audio

        inserted=None
        def own(item):
            nonlocal inserted
            self.active_guard(manager,permit_cancel=False)
            uid=check(item.GetUniqueId(),'新增片段未返回身份')
            media=item.GetMediaPoolItem()
            check(media and media.GetUniqueId()==source.GetUniqueId(),'写入媒体与素材箱的原文件不符')
            check(uid not in self.added and uid not in self._baseline_ids,'新增音频与已有片段身份冲突')
            self.added.add(uid)
            if row.get('sfx_reference')=='original':
                row['sfx_item_uid']=uid
            inserted=(uid,item)

        try:
            item=clips.append(draft,pool,source,row,facts,guard=guard,on_insert=own,
                              allow_fade_review='gain_envelope' not in row)
            check(inserted and item.GetUniqueId()==inserted[0],'写入返回的音频片段身份不符')
            return item
        finally:
            if inserted:
                uid,item=inserted
                self.active_guard(manager,permit_cancel=False)
                observed=written_audio(item,row['track'])
                check(observed['uid']==uid,'新增音频在写入时发生变化')
                self.written[uid]=observed

    def apply(self,evidence,specs):
        from audio_track_contract import FIXED_NAMES
        from isolation_sound import source_effects
        from native import clips,markers
        from score_bins import RESULT_BIN,ScoreBins
        from score_outcome import result_details
        from score_timeline import (UnsafeScoreEdit,fingerprint,inspect,native_rows,project_timeline,
                                    verify_preserved)

        check(all(self.include_music and spec.get('role')=='music' if spec.get('music_reference')=='original'
                  else self.include_sfx and spec.get('role')=='sfx' for spec in specs),
              '编辑计划包含本次未选择的音频用途')
        for spec in specs:
            clips.check_original_effect(spec)
        # The standalone copy does not pass through episode plan recovery.
        # Reuse its source-version check before touching the working timeline.
        versioned=[spec for spec in specs if 'sfx_source_version' in spec]
        if versioned:
            from plan_receipt import _check_audio
            _check_audio(dict(audio=versioned,timeline_frames=evidence['frames']))
        if any(spec.get('requires_isolated_a1_check') for spec in specs):
            self.progress.publish('source_check','正在按素材原声核对音效落点',75)
            selected=source_effects(dict(self.job,**evidence.get('sfx_context',{})),self.work,
                dict(audio=specs,dialogue_segments=evidence['dialogue'],timeline_frames=evidence['frames'],
                     sfx_mix_reference_tracks=evidence.get('existing_mix',())))
            specs=[selected.get(i,spec) for i,spec in enumerate(specs)
                   if not spec.get('requires_isolated_a1_check') or i in selected]
            self.cancel()

        library=clips.library_identities(specs,self.project_id,self.draft_id)
        with resolve_session(self.job,self.work) as app:
            manager=app.GetProjectManager()
            project,source=project_timeline(manager,self.project_id,self.source_id)
            _,draft=project_timeline(manager,self.project_id,self.draft_id)
            previous=project.GetCurrentTimeline()
            previous_id=_timeline_id(previous)
            interrupted=False
            try:
                self.cancel()
                if previous_id not in (self.entry_timeline_id,self.draft_id):
                    raise UnsafeScoreEdit('达芬奇已切换时间线，已暂停配乐音效写入')
                if project.IsRenderingInProgress():
                    raise UnsafeScoreEdit('达芬奇正在渲染，请完成渲染后重试')
                self.verify_source(manager,project,source,previous_id,'源时间线在分析期间已有剪辑改动')
                _select_timeline(project,draft,self.source_id,'无法重新打开配乐音效工作副本',manager=manager)
                guard=lambda permit_cancel=True:self.active_guard(manager,permit_cancel=permit_cancel)
                guard()
                state,items=inspect(project,draft)
                if draft.GetName()!=self.draft_name or fingerprint(state)!=self.draft_fingerprint:
                    raise UnsafeScoreEdit('工作副本在分析期间已有人工改动，已保留')
                guard()
                pool=project.GetMediaPool()
                bins=ScoreBins(pool,source,draft,guard)
                paths={spec['path'] for spec in specs}
                check(all(Path(path).is_file() for path in paths),'配乐或音效文件已离线，副本保留原音频')
                self.register('editing')
                detected=evidence['isolation'] if self.include_music else {}
                allowable={row['uid']:row for row in self.selection['source']
                           if not row.get('ambient_only') and not row.get('preserve_only')}
                check(detected.keys()<=allowable.keys(),'分离计划误指向不属于素材原声的片段')
                for uid,settings in detected.items():
                    guard()
                    if clips.read_voice_isolation(items[uid])!=settings:
                        clips.set_voice_isolation(items[uid],settings)
                        clips.verify_voice_isolation(items[uid],settings)
                        self.isolation[uid]=settings
                from native.effect_import import prepare
                def load(rows,proofs,optional):
                    return bins.import_sources({s['path'] for s in rows},self.job,proofs,optional=optional)
                guard()
                context=dict(dialogue_segments=evidence.get('dialogue',()),timeline_frames=evidence.get('frames'),
                             sfx_mix_reference_tracks=evidence.get('existing_mix',()))
                sources,facts,resolved,events=prepare(dict(self.job,**evidence.get('sfx_context',{})),
                                                       self.work,specs,library,load,context)
                specs=[s for s in resolved if s is not None]
                curve_notice=''
                if self.include_music:
                    from score_keyframes import compact_for_copy
                    specs,curve_notice=compact_for_copy(app,pool,specs,facts,state,
                        verified_clock=evidence.get('verified_score_clock',False))
                summary=evidence.get('selection_summary',{})
                skipped=sum(e['action']=='skip' for e in events)
                if events and 'sfx' in summary:
                    summary=dict(summary,sfx=dict(summary['sfx'],planned=summary['sfx']['planned']-skipped))
                details=result_details(summary,specs)
                if curve_notice:
                    details['music_note']='。'.join(filter(None,[details.get('music_note'),curve_notice]))
                    details['music_keyframe_notice']=curve_notice
                if events:
                    self.import_events=events
                    notice=f'音效导入替补 {len(events)-skipped} 处，跳过 {skipped} 处'
                    details['sfx_note']='。'.join(filter(None,[details.get('sfx_note'),notice]))
                # Re-evaluate removals after checking imports. Keep previous
                # effects if no new effect can be written safely.
                replacements={spec['role'] for spec in specs}
                selected_removals=[row for row in self.selection['remove']
                                   if row['score_role'] in replacements]
                guard()
                rows=native_rows(specs,facts,state,dict(self.selection,remove=selected_removals),
                                 attacks=evidence.get('native_attacks'))
                curve_count=sum('gain_envelope' in spec for spec in specs)
                if curve_count:
                    from native import volume_keys
                    check(curve_count==sum('gain_envelope' in row for row in rows),'原生配乐曲线映射不完整')
                    for row in rows:
                        if 'gain_envelope' in row:
                            volume_keys.key_points(row)
                slots={row['track'] for row in rows}
                guard()
                before_remove,items=inspect(project,draft)
                verify_preserved(self.baseline,before_remove,set(),set(),self.isolation,set())
                self._baseline_ids={row['uid'] for track in self.baseline['tracks'] for row in track['items']}
                guard()
                old=[items[row['uid']] for row in selected_removals]
                if old:
                    check(draft.DeleteClips(old,False),'副本的旧配乐或音效移除失败')
                    self.removed.update(item['uid'] for item in selected_removals)
                for index in range(draft.GetTrackCount('audio')+1,max(slots,default=0)+1):
                    guard()
                    check(draft.AddTrack('audio','stereo'),f'无法在副本创建 A{index} 音轨')
                    self.created.add(('audio',index))
                    check(draft.SetTrackName('audio',index,FIXED_NAMES[str(index)]),f'无法命名副本的 A{index} 音轨')
                for index in sorted(slots):
                    guard()
                    if not draft.GetIsTrackEnabled('audio',index):
                        check(draft.SetTrackEnable('audio',index,True),f'无法启用副本的 A{index} 音轨')
                    self.enabled.add(('audio',index))
                self.progress.publish('writing',f'正在向副本写入{self.label}',84)
                for row in rows:
                    guard()
                    path=clips.file_key(row['path'])
                    self._append_audio(manager,draft,pool,sources[path],row,facts[path],guard)
                    guard()
                check(len(self.added)==len(rows),'新增音频的片段身份没有逐一对应')
                effects=[(row,row['spec']) for row in rows if row['spec'].get('sfx_peak_profile')]
                if effects:
                    from sfx_guide import timeline_placement
                    timeline_placement(self.work,effects,evidence['frames']/25)
                audio_review=_fade_review(rows)
                guard()
                state,_=inspect(project,draft)
                verify_preserved(self.baseline,state,self.removed,self.added,self.isolation,self.enabled,self.created)
                self.verify_source(manager,project,source,self.draft_id,'源时间线在写入期间发生变化')
                _select_timeline(project,draft,self.source_id,'无法选择待保存的配乐音效副本',manager=manager)
                guard()
                if curve_count:
                    from score_keyframes import replace_for_copy
                    self.progress.publish('writing','正在核对配乐音量关键帧与原有剪点',91)
                    draft,receipt=replace_for_copy(self,app,manager,project,source,draft,bins,rows,facts,
                                                   _select_timeline)
                    details.update(music_keyframed_clips=receipt['clips'],music_keyframes=receipt['keyframes'])
                    notice=f"{receipt['clips']} 个配乐片段使用了 {receipt['keyframes']} 个音量关键帧"
                    details['music_note']='。'.join(filter(None,[details.get('music_note'),notice]))
                    guard()
                if audio_review:
                    self.audio_review_receipt=markers.apply_audio_review(draft,audio_review.get('review_issues',()),
                        guard,on_added=self.review_markers.__setitem__)
                    marked,_=inspect(project,draft)
                    verify_preserved(self.baseline,marked,self.removed,self.added,self.isolation,self.enabled,
                                     self.created,added_markers=self.review_markers)
                    guard()
                bins.archive(draft)
                guard()
                check(draft.SetName(self.final_name),'无法命名配乐完成的副本')
                # From this point a failed save might already have persisted a valid timeline.
                self.saved=True
                self.register('saving')
                self.active_guard(manager,permit_cancel=False)
                if not manager.SaveProject():
                    raise UnsafeScoreEdit('配乐音效副本保存结果待核对，已保留该时间线')
                self.active_guard(manager,permit_cancel=False)
                bins.verify(draft)
                check(draft.GetName()==self.final_name,'保存后配乐音效副本的名称发生变化，请核对')
                saved,items=inspect(project,draft)
                verify_preserved(self.baseline,saved,self.removed,self.added,self.isolation,self.enabled,
                                 self.created,added_markers=self.review_markers)
                for row in rows:
                    item=check(clips.addressed_item(draft,row),'保存后缺少新增的原生音频片段')
                    check(item.GetUniqueId() in self.added,'保存后的音频片段不属于本任务')
                    if row.get('sfx_reference')=='original':
                        check(item.GetUniqueId()==row['sfx_item_uid'],'保存后音效原文件的引用位置发生变化')
                    clips.validate(item,draft,row,facts[clips.file_key(row['path'])])
                if curve_count:
                    from score_keyframes import added_rows
                    added_rows(saved,self,rows)
                    self.active_guard(manager,permit_cancel=False)
                    volume_keys.verify_timeline(draft,rows,app.EXPORT_DRT)
                    self.active_guard(manager,permit_cancel=False)
                self.verify_source(manager,project,source,self.draft_id,'保存后源时间线读回有变化')
                _select_timeline(project,draft,self.source_id,'副本已保存，无法定位到副本',manager=manager)
                result=dict(project_id=self.project_id,source_timeline_id=self.source_id,
                            timeline_id=self.draft_id,timeline_name=self.final_name,bin_name=RESULT_BIN,
                            audio_bin_name=bins.audio_name if bins.audio is not None else None,
                            music_clips=sum(row['role']=='配乐' for row in rows),
                            sound_effects=sum(row['role']=='音效' for row in rows),**details)
                if audio_review:
                    result.update(audio_review_required=True,audio_review_reason=audio_review.get('reason'),
                                  audio_review_marker_count=self.audio_review_receipt['marker_count'],
                                  audio_review_marker_warnings=self.audio_review_receipt['warnings'])
                self.register('completed',result=result)
                return result,specs
            except (IsolatedAudioRecoveryError,UnsafeScoreEdit):
                interrupted=True
                raise
            finally:
                if not self.saved and not interrupted and not self.curve_pending:
                    _restore_selection(manager,project,previous,{self.source_id,self.draft_id})

    def rollback(self):
        from score_timeline import UnsafeScoreEdit,fingerprint,inspect,project_timeline,verify_preserved

        if self.saved or self.curve_pending or not self.draft_id:
            return
        if not hasattr(self,'draft_fingerprint'):
            raise UnsafeScoreEdit('副本初始状态未经核对，已保留该时间线')
        with resolve_session(self.job,self.work,allow_cancel=False) as app:
            manager=app.GetProjectManager()
            project,draft=project_timeline(manager,self.project_id,self.draft_id)
            check(not project.IsRenderingInProgress(),'达芬奇正在渲染，未完成副本已保留')
            previous=project.GetCurrentTimeline()
            previous_id=_timeline_id(previous)
            try:
                _select_timeline(project,draft,previous_id,'无法核对本次未完成副本',manager=manager)
                state,_=inspect(project,draft)
                check(draft.GetName()==self.draft_name,'工作副本已改名，保留该时间线')
                if self.review_markers or fingerprint(state)!=self.draft_fingerprint:
                    verify_preserved(self.baseline,state,self.removed,self.added,self.isolation,self.enabled,
                                     self.created,added_markers=self.review_markers)
                for track in state['tracks']:
                    for row in track['items']:
                        if row['uid'] in self.added:
                            check(row==self.written.get(row['uid']), '副本新增片段已有人手修改，保留该时间线')
                if self.curve_rows:
                    from native import volume_keys
                    volume_keys.verify_timeline(draft,self.curve_rows,app.EXPORT_DRT)
                project,draft=project_timeline(manager,self.project_id,self.draft_id)
                check(draft.GetName()==self.draft_name and fingerprint(inspect(project,draft)[0])==fingerprint(state),
                      '工作副本在回收前已有变化，已保留')
                target=previous if previous_id not in (None,self.draft_id) else project_timeline(
                    manager,self.project_id,self.source_id)[1]
                _select_timeline(project,target,self.draft_id,'无法离开待回收的工作副本',manager=manager)
                if self.curve_rows:
                    from score_keyframes import check_retirement
                    check(self.draft_id==self.curve_transfer['candidate_uid']!=self.source_id,
                          '曲线副本身份与登记不符，已保留')
                    check_retirement(project,draft,self.draft_id,self.curve_transfer['candidate_media_uid'],
                                     self.draft_name)
                project_timeline(manager,self.project_id,self.draft_id)
                _require_current(project,_timeline_id(target),'达芬奇已切换时间线，未完成副本已保留')
                check(not project.IsRenderingInProgress(),'达芬奇正在渲染，未完成副本已保留')
                check(project.GetMediaPool().DeleteTimelines([draft]),'无法回收本次生成的未完成副本')
                self.register('rolled_back')
            finally:
                if previous_id!=self.draft_id:
                    _restore_selection(manager,project,previous,{self.draft_id})


def run_item(editor,library):
    from cut_decisions import sound
    from local_evidence import ModelPool
    from score_evidence import prepare,protected_effect_context
    from score_timeline import rate
    from score_outcome import remember_effects,remember_music,selection_summary

    work,job,progress=editor.work,editor.job,editor.progress
    progress.publish('snapshot','正在读取所选时间线并复制工作副本',12)
    references=editor.prepare(library)
    progress.items[progress.index]['source_timeline_name']=editor.source_name
    retained_pcm=references.pop('retained_mix',None)
    editor.cancel()
    progress.publish('evidence','正在对齐实际剪点、同期声与对白',28)
    report=dict(warnings=[])
    evidence=prepare(job,work,editor.baseline,editor.selection,references,report,
                     allow_new_isolation=editor.include_music)
    if editor.include_music:
        from episode_context import attach_score_context
        job=attach_score_context(job,getattr(editor,'script_sources',{}),editor.source_id,evidence,report)
        # Standalone timelines often have no reliable episode number. Vary ties
        # without inventing an episode or changing the dialogue/script lookup.
        job['_score_audition_key']=editor.source_id
        note=report['score_script'].get('reason')
        if note and job.get('_score_script'):
            report['warnings'].append(note)
    existing_mix=[]
    if retained_pcm:
        seconds=(editor.selection['end']-editor.selection['first'])/rate(editor.baseline['fps'])
        existing_mix.append(dict(role='music',path=str(retained_pcm),source_in_s=0.,
                                 source_out_s=float(seconds),record_start_s=0.,gain_db=0.,
                                 record_length_frames=evidence['frames']))
        report['retained_mix']=dict(reference=existing_mix[0],items=[
            dict(track=row['track'],name=row['text'],clip_id=row['uid'])
            for row in editor.selection['retained_mix']])
    evidence['existing_mix']=existing_mix
    context=protected_effect_context(editor.baseline,editor.selection) if editor.include_sfx else {}
    if editor.include_music:
        from audio_track_contract import MUSIC_TRACKS
        # A local level ramp may use the second music lane briefly. Only
        # offer this option when both lanes are known clear for this score.
        removable={r['uid'] for r in editor.selection.get('remove',())}
        free={tr['index'] for tr in editor.baseline['tracks'] if tr['kind']=='audio'
              and tr['index'] in MUSIC_TRACKS and not tr.get('locked') and tr.get('enabled')
              and all(row.get('uid') in removable for row in tr.get('items',()))}
        context['_score_tail_lanes']=set(MUSIC_TRACKS)<=free
    if editor.include_sfx:
        from audio_track_contract import EFFECT_TRACKS
        locked={tr['index'] for tr in editor.baseline['tracks'] if tr['kind']=='audio' and tr.get('locked')}
        context['_sfx_lane_count']=sum(lane not in locked for lane in EFFECT_TRACKS)
    evidence['sfx_context']=context
    protected=context.get('_sfx_protected_ranges')
    if protected:
        report['sfx_protected_ranges']=protected
    editor.cancel()
    model_label=(job.get('model_profile') or {}).get('label') or '决策模型'
    progress.publish('planning',f'{model_label} 正在按成片决定{editor.label}',45)
    import api_episode
    job=api_episode.begin(job,work,report)
    with ModelPool(work) as pool, window_progress(job,progress.window):
        specs=sound(dict(job,_model_pool=pool,**context),work,
                    evidence['lines'],evidence['cues'],evidence['frames'],report,
                    dialogue_segments=evidence['dialogue'],picture=evidence['picture'],rows=evidence['rows'],
                    tail_frames=0,include_music=editor.include_music,include_sfx=editor.include_sfx,
                    existing_mix=existing_mix)
    spots=report.get('editorial_sound_spots',{})
    model_failed=editor.include_sfx and not spots.get('model_used') and (
        spots.get('reason') or spots.get('unavailable_blocks'))
    if model_failed and editor.include_music:
        specs=[spec for spec in specs if spec.get('music_reference')=='original']
        report['warnings'].append(f'{model_label} 未完成音效判断，详见模型日志')
    if editor.include_sfx and not library[1] and not job.get('_library_warnings',{}).get('sfx'):
        report['warnings'].append(SFX_SETUP)
    evidence['native_attacks']={spot['frame']:spot['native_frame'] for spot in spots.get('events',())
                                if type(spot.get('native_frame')) is int}
    plan_path=work/'配乐音效计划.json'
    summary=selection_summary(report,job.get('_score_sources',{}),specs)
    report['selection_summary']=evidence['selection_summary']=summary
    write(plan_path,dict(audio=specs,report=report))
    if editor.include_music:
        plan=report['music_plan']
        clock=report.get('score_evidence',{})
        evidence['verified_score_clock']=(clock.get('audio_method')=='resolve_reference'
                                          and str(clock.get('native_fps')) in ('25','25.0'))
        gaps=plan['coverage']['uncovered_frames']
        # A one-frame tail after retained sound cannot hold its own fade.
        # Keep the earlier valid score, never clear existing music for an empty plan.
        short_tail=(gaps==1 and any(s.get('music_reference')=='original' for s in specs)
                    and any(n.get('unscored') and n.get('record_frames')==[evidence['frames']-1,evidence['frames']]
                            for n in plan.get('selection_notes',())))
        check(gaps==0 or short_tail,
              '所选音乐素材还无法覆盖全片，旧配乐已保留')
        check(report['music_plan']['narrative_analysis'].get('model_used'), f'{model_label} 未完成配乐判断，请查阅模型日志')
    if model_failed and not editor.include_music:
        raise RuntimeError(f'{model_label} 未完成音效判断，请查阅模型日志')
    editor.cancel()
    progress.publish('preparing_write','正在核对副本、轨位和素材文件',70)
    result,specs=editor.apply(evidence,specs)
    if result.get('music_keyframe_notice'):
        report['warnings'].append(result['music_keyframe_notice'])
    if result.get('music_keyframes'):
        report['music_keyframes']=dict(clips=result['music_keyframed_clips'],keyframes=result['music_keyframes'])
    if getattr(editor,'import_events',None):
        report['sfx_import_events']=editor.import_events
        report['warnings'].extend(event['message'] for event in editor.import_events)
    if editor.include_music:
        remember_music(editor.job,specs)
    if editor.include_sfx:
        remember_effects(editor.job,specs,report,frames=evidence['frames'])
    for field in ('music_note','sfx_note'):
        if result.get(field):
            print(result[field],flush=True)
    if result.get('audio_review_required'):
        report['audio_review_markers']=editor.audio_review_receipt
        if result['audio_review_reason']:
            report['warnings'].append(result['audio_review_reason'])
        report['warnings'].extend(result['audio_review_marker_warnings'])
    if editor.include_music and not any(s.get('role')=='music' for s in specs):
        kept=sum(row['score_role']=='music' for row in editor.selection['remove'])
        if kept:
            note=f'副本保留原有 {kept} 个配乐片段'
            report['warnings'].append(note)
            result['music_note']='，'.join(filter(None,[result.get('music_note'),note]))
    if editor.include_sfx and not result['sound_effects']:
        kept=sum(row['score_role']=='sfx' for row in editor.selection['remove'])
        note=result.get('sfx_note') or '本次没有通过核对的新音效'
        if kept:
            note+=f'，副本保留原有 {kept} 个音效片段'
        report['warnings'].append(note)
        report.setdefault('sound_events',{}).update(previous_effects_retained=kept,replacement_message=note)
    try:
        write(plan_path,dict(audio=specs,report=report,result=result))
    except OSError as error:
        report['warnings'].append(f'副本已保存，计划记录覆写失败 · {error}')
    return result,report['warnings']


def run_task(work):
    from model_transport import episode_detail, request_progress
    from model_api import is_api
    from score_timeline import UnsafeScoreEdit,index_libraries
    from score_workspace import finish_interrupted
    from native.markers import AUDIO_REVIEW_MESSAGE

    work=Path(work).resolve(strict=True)
    request=read(work/'request.json')
    progress=Progress(work,request)
    include_music,include_sfx=progress.data['include_music'],progress.data['include_sfx']
    label=edit_label(include_music,include_sfx)
    warnings=[]
    try:
        check(progress.timeline_ids and all(isinstance(uid,str) and uid.strip() for uid in progress.timeline_ids)
              and len(set(progress.timeline_ids))==len(progress.timeline_ids),'所选时间线身份无效或重复')
        check(type(include_music) is bool and type(include_sfx) is bool and (include_music or include_sfx),
              '请至少选择配乐或音效')
        check_cancel({},work)
        progress.publish('preflight','正在检查决策模型和音频素材库',round(4/len(progress.items)))
        job=dict(build_job(request),_cancel_file=str(work/'cancel.requested'))
        check_cancel(job,work)
        music=[]
        effects=[]
        if include_music:
            from music_history import file_key
            from music_score import BatchMusicPool,candidate_paths

            job['_batch_music_pool']=BatchMusicPool()
            job['_previous_music_paths']={file_key(row['path']) for row in job.get('music_candidates',())
                                          if row.get('path') and row.get('previously_used')}
            music=[row['path'] for row in candidate_paths(job)]
        if include_sfx:
            job['_batch_sfx_history']=[]
            effects=[row['path'] for row in job.get('sfx_candidates',())]
            if job.get('sfx_file'):
                effects.append(job['sfx_file'])
        notices=job.get('_library_warnings',{})
        check(not include_music or music,notices.get('music') or
              '未找到可用的完整原曲，请在「素材与模板」的「音乐」栏选择音乐目录或总库索引')
        check(not include_sfx or include_music or effects,notices.get('sfx') or SFX_SETUP)
        from score_outcome import describe_sources
        job['_score_sources']=describe_sources(request,job,(music,effects))
        for role,source in job['_score_sources'].items():
            title='音乐' if role=='music' else '音效'
            mode={'manual':'手动指定','virtual':'虚拟素材库','automatic':'自动查找'}[source['mode']]
            print(f"{title}来源 · {mode} · {source['candidates']} 个候选",flush=True)
        library_index=index_libraries(music,effects,registered=job.get('_virtual_audio'))
        for index,item in enumerate(progress.items):
            check_cancel(job,work)
            progress.start_item(index)
            item_work=work/f'时间线_{index+1:03d}'
            editor=EditCopy(dict(request,timeline_id=item['source_timeline_id']),progress,job,work=item_work,
                            library_index=library_index)
            try:
                item_work.mkdir()
                try:
                    def api_update(message, finished):
                        if finished:
                            item['model_detail']=episode_detail(item_work,job['model_profile'])
                        progress.publish(progress.data.get('stage','planning'),message)

                    with request_progress(api_update):
                        result,notes=run_item(editor,(music,effects))
                finally:
                    if is_api(job.get('model_profile')):
                        item['model_detail']=episode_detail(item_work,job['model_profile'])
                        print(item['model_detail'],flush=True)
            except Exception as error:
                if editor.source_name:
                    item['source_timeline_name']=editor.source_name
                if not isinstance(error,(IsolatedAudioRecoveryError,UnsafeScoreEdit)):
                    try:
                        editor.rollback()
                    except Exception as recovery:
                        raise UnsafeScoreEdit(f'{error}。未完成副本需要核对 · {recovery}') from recovery
                if editor.saved or isinstance(error,(CancelledError,IsolatedAudioRecoveryError,UnsafeScoreEdit)):
                    raise
                traceback.print_exc()
                progress.finish_item(state='failed',error=str(error))
                progress.publish('item_failed',str(error),100)
            else:
                progress.finish_item(source_timeline_name=editor.source_name or item['source_timeline_name'],
                                     state='completed',result=result)
                if len(progress.items)>1:
                    notes=[f'{item["source_timeline_name"]} · {note}' for note in notes]
                warnings.extend(notes)
                fields=dict(result=result) if len(progress.items)==1 else {}
                message=AUDIO_REVIEW_MESSAGE if result.get('audio_review_required') else '副本已保存并读回核对'
                progress.publish('item_completed',message,100,warnings=warnings,**fields)
            progress.index=None
    except Exception as error:
        cancelled=isinstance(error,CancelledError)
        if not cancelled:
            traceback.print_exc()
        message=f'已取消自动{label}' if cancelled else str(error)
        if progress.index is not None:
            progress.finish_item()
        progress.index=None
        state='cancelled' if cancelled else 'failed'
        finish_interrupted(progress.items,message,cancelled=cancelled)
        skipped=sum(item['state']=='skipped' for item in progress.items)
        if skipped and len(progress.items)>1:
            message+=f' · {skipped} 条未执行'
        progress.publish(state,message,state=state,error=None if cancelled else message,warnings=warnings)
        return 2 if cancelled else 1
    failures=[item for item in progress.items if item['state']=='failed']
    review_count=sum(bool((item['result'] or {}).get('audio_review_required')) for item in progress.items)
    if failures:
        message=(failures[0]['error'] if len(progress.items)==1 else
                 f'批次完成，{len(progress.items)-len(failures)} 条已保存，{len(failures)} 条失败')
        if review_count:
            message+=f'，{review_count} 条音频需复核'
        progress.publish('failed',message,100,state='failed',error=message,warnings=warnings)
        return 1
    message='副本已保存并读回核对' if len(progress.items)==1 else f'{len(progress.items)} 条副本已保存并读回核对'
    if review_count:
        message=(AUDIO_REVIEW_MESSAGE if len(progress.items)==1 else
                 f'{len(progress.items)} 条副本已保存，{review_count} 条音频需复核')
    progress.publish('completed',message,100,state='completed',warnings=warnings)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--context',action='store_true')
    action.add_argument('--work',type=Path)
    parser.add_argument('--installation',type=Path)
    parser.add_argument('--resolve-home',type=Path)
    args=parser.parse_args()
    if args.context:
        try:
            result=context(args.installation,args.resolve_home)
        except (RuntimeError,OSError,ValueError) as error:
            result=dict(ok=False,error=str(error))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return 0
    from score_workspace import confirm_worker_launch
    confirm_worker_launch(args.work)
    return run_task(args.work)


if __name__=='__main__':
    raise SystemExit(main())
