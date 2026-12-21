"""Local DaVinci Resolve 21.1 executor. No network or model API calls.

Run with ResolvePython.exe. Creative decisions belong in the reviewed-by-Codex
plan; this module never infers a story from filenames or silence.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import sys
import time
import unicodedata

# ResolvePython does not always add the running script directory to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def require(ok, message):
    if not ok: raise RuntimeError(message)
    return ok


def is_output_fps25(value):
    return bool(re.fullmatch(r'\s*25(?:\.0+)?\s*(?:DF|NDF)?\s*', str(value), re.I))


def timeline_frame_rate(timeline):
    getter=getattr(timeline,'GetSettings',None)
    settings=getter() if callable(getter) else None
    if isinstance(settings,dict) and settings.get('timelineFrameRate') is not None:
        return settings['timelineFrameRate']
    getter=getattr(timeline,'GetSetting',None)
    return getter('timelineFrameRate') if callable(getter) else None


class EpisodeConflict(RuntimeError):
    """A proved pre-edit refusal, not an unknown in-flight native operation."""
    def __init__(self,message,code='episode_conflict',details=None):
        super().__init__(message)
        self.code=code
        self.details=details or {}

    def result(self):
        return {'status':'episode_conflict','code':self.code,'error':str(self),
                'no_edit_mutation_performed':True,'reconcile_required':False,
                'details':self.details}


def refuse_unless(ok,message,code='episode_conflict',details=None):
    if not ok:
        raise EpisodeConflict(message,code,details)
    return ok


def native_uid(obj,label):
    value=obj.GetUniqueId()
    require(isinstance(value,str) and value.strip(),label+' has no readable native UID')
    return value


def legacy_equal(expected,actual):
    """Compare every old field, permitting only newly added snapshot fields."""
    if isinstance(expected,dict):
        return isinstance(actual,dict) and all(key in actual and legacy_equal(value,actual[key])
                                               for key,value in expected.items())
    if isinstance(expected,list):
        return isinstance(actual,list) and len(expected)==len(actual) and all(
            legacy_equal(a,b) for a,b in zip(expected,actual))
    return expected==actual


def timeline_content(row):
    """Markers are review annotations; every native content field remains bound."""
    return {key:value for key,value in row.items() if key!='markers'}


def defer_marker_retirement(state,rows):
    for row in rows:
        receipt=row.get('marker',{})
        if receipt.get('token','').startswith('autoedit:error:'):
            state.setdefault('marker_retirement_queue',{})[receipt['token']]=receipt


def pending_check(state,checkpoint,timeline,source,code,message,at=0,evidence=None,persist=True):
    """Persist unresolved quality/ledger work without discarding completed edits."""
    if type(at) not in (int,float) or not math.isfinite(at):
        at=0
    key=source+':'+str(code)
    row=dict(evidence or {})
    row.update(source=source,code=str(code),message=str(message),at=int(at),
               marker={'status':'pending','reason':'deferred_to_batch_end','original_at':int(at)})
    rows=state.setdefault('pending_checks',[])
    defer_marker_retirement(state,[old for old in rows if (old.get('source'),old.get('code'))==(source,str(code))])
    rows[:]=[old for old in rows if (old.get('source'),old.get('code'))!=(source,str(code))]
    rows.append(row)
    if persist:write_json(checkpoint,state)
    return row


def replace_pending_report(state,checkpoint,timeline,source,report):
    defer_marker_retirement(state,[row for row in state.get('pending_checks',[]) if row.get('source')==source])
    state.setdefault('pending_checks',[])[:]=[row for row in state.get('pending_checks',[])
                                             if row.get('source')!=source]
    for index,row in enumerate(report.get('pending',[])):
        if not isinstance(row,dict):
            row={'message':str(row)}
        pending_check(state,checkpoint,timeline,source,str(row.get('code','pending'))+':'+str(index),
                      row.get('message',row),row.get('at',row.get('where',0)),evidence=row,persist=False)
    write_json(checkpoint,state)


def record_planning_report(state,checkpoint,timeline,report):
    """Keep planning review limitations through save/reopen without double counting."""
    state['planning_readiness']=report
    # These inherited warnings have their own native check/marker workflows.
    # Keep the complete report above, but add only new planning findings here.
    pending=[row for row in report.get('pending',[])
             if row.get('check') not in ('sound','subtitles','coverage')]
    replace_pending_report(state,checkpoint,timeline,'planning_readiness',{'pending':pending})


def replace_warning_report(state,source,rows):
    old=state.setdefault('warning_checks',[])
    defer_marker_retirement(state,[row for row in old if row.get('source')==source])
    old[:]=[row for row in old if row.get('source')!=source]
    for index,row in enumerate(rows):
        row=dict(row) if isinstance(row,dict) else {'message':str(row)}
        row.update(source=source,code=str(row.get('code','warning'))+':'+str(index),
                   at=row.get('at',row.get('where',0)),
                   marker={'status':'pending','reason':'deferred_to_batch_end'})
        old.append(row)


def completed_status(state):
    if state.get('audio_normalization_required_incomplete'):
        return 'incomplete'
    return 'built_with_pending' if (state.get('pending_checks') or
            state.get('marker_flush',{}).get('status')=='pending') else 'built'


def compact_pending_checks(rows):
    """Keep batch-end reasons visible without expanding repeated evidence."""
    groups={}
    for row in rows:
        from safe_markers import diagnostic_class
        key=(str(row.get('source','')),diagnostic_class(row.get('code','pending')))
        if key in groups:
            groups[key]['count']+=1
        elif len(groups)<8:
            groups[key]={'source':key[0],'code':key[1],'count':1,
                         'message':str(row.get('message',''))[:100]}
    return list(groups.values())


def connect():
    import DaVinciResolveScript as d
    return require(d.scriptapp('Resolve'),'Resolve is unavailable; enable local scripting and open Resolve Studio')


def validated_project_name(value):
    require(isinstance(value,str) and value.strip(),'Project name is required')
    value=value.strip()
    require(not any(unicodedata.category(c)=='Cc' for c in value),'Project name contains control characters')
    return value


def canonical_episode(value):
    """One unambiguous positive episode number; never infer from a filename."""
    require(type(value) in (str,int),'Episode must be a positive integer number')
    text=str(value).strip()
    require(bool(re.fullmatch(r'[0-9]+',text)) and int(text)>0,
            'Episode must be a positive integer number without labels or ranges')
    return str(int(text))


def validate_naming_contract(plan,registry=None,allow_split=False,episode=None):
    """Old names are usable only through an existing script binding."""
    name=validated_project_name(plan.get('project'))
    title=normalized_script_title(plan.get('script_title',''))
    binding=script_binding(registry or {},title)
    if title and not allow_split and not binding:
        refuse_unless(name==title,'New script project must equal script_title exactly',
                      'project_name_contract')
    if title and not allow_split and (not binding or binding.get('naming_contract')=='script-title-episode-number-v1'):
        number=canonical_episode(episode if episode is not None else plan.get('episode',plan.get('timeline')))
        if 'episode' in plan:
            refuse_unless(canonical_episode(plan['episode'])==number,'Plan episode differs from requested episode',
                          'episode_name_contract')
        refuse_unless(plan.get('timeline')==number and plan.get('bin',number)==number,
                      'New episode timeline and root media bin must equal the pure episode number',
                      'episode_name_contract')
    elif 'episode' in plan:
        canonical_episode(plan['episode'])
    return name


def safe_current(pm,registry=None,target_name=None):
    p=pm.GetCurrentProject()
    # Reading the explicitly targeted active project does not save it before
    # ownership has been checked. Unknown same-name objects remain untouched.
    if p and target_name and p.GetName()==target_name:
        return
    library=project_library_identity(pm)
    registered=bool(p and any(row.get('project')==p.GetName() and
                    row.get('project_uid')==native_uid(p,'Project') and
                    all(key not in row or row[key]==library.get(key) for key in ('database','folder'))
                    for row in (registry or {}).get('titles',{}).values()))
    require(not p or p.GetName().startswith(('AUTOEDIT_','SAMPLE_ANALYSIS_')) or
            registered or
            (p.GetName()=='Untitled Project' and p.GetTimelineCount()==0 and not p.GetMediaPool().GetRootFolder().GetClipList()),
            'An unrelated user project is active. No project was switched or changed.')
    # SaveProject on an empty Untitled Project opens a modal naming dialog.
    if p and p.GetName()!='Untitled Project': require(pm.SaveProject(),'Could not save the current project')


def load_project(r,name):
    name=validated_project_name(name)
    pm=r.GetProjectManager();safe_current(pm,load_project_registry(default_project_registry()),name)
    p=pm.GetCurrentProject()
    if not p or p.GetName()!=name:p=require(pm.LoadProject(name),'Owned project not found in current library folder: '+name)
    return p


def validate_plan(plan,allow_missing_media=False):
    require(isinstance(plan,dict) and plan.get('schema_version')==1,'Plan schema_version must be 1')
    from audio_normalization import validate_policy
    validate_policy(plan)
    name=validated_project_name(plan.get('project'))
    require(bool(plan.get('script_title')) or name.startswith('AUTOEDIT_'),
            'A script_title is required for an unprefixed editing project')
    if 'script_title' in plan:
        require(isinstance(plan['script_title'],str) and plan['script_title'].strip(), 'script_title must be nonempty')
    require(plan.get('timeline'),'Timeline name is required')
    if 'episode' in plan:canonical_episode(plan['episode'])
    fps=plan.get('fps'); require(fps in (24,25,30),'First release supports integer 24/25/30 fps only')
    require(type(plan.get('duration')) is int and plan['duration']>0,'duration must be positive integer timeline frames')
    require(plan.get('width',0)>0 and plan.get('height',0)>0,'Positive output dimensions required')
    require(plan.get('video'),'At least one video segment required')
    if plan.get('timeline_template'):
        require(Path(plan['timeline_template']).is_file() and Path(plan['timeline_template']).suffix.lower()=='.drt','Missing DRT timeline template')
    for kind in ('video','audio'):
        for s in plan.get(kind,[]):
            if not allow_missing_media:
                require(Path(s['path']).is_file(),'Missing media: '+s['path'])
            require(type(s['in']) is int and type(s['out']) is int and 0<=s['in']<s['out'],'Source in/out must be nonnegative integer half-open frames')
            require(type(s.get('source_fps')) in (int,float) and math.isfinite(s['source_fps']) and s['source_fps']>0,'source_fps required and finite')
            require(type(s.get('at',0)) is int and s.get('at',0)>=0,'at must be a nonnegative timeline frame')
            require(type(s.get('track',1)) is int and s.get('track',1)>0,'track must be positive')
            if 'gain_db' in s:require(-100<=s['gain_db']<=24,'Unreasonable gain')
            if s.get('linear_zoom'):
                z=s['linear_zoom']
                require(kind=='video' and isinstance(z,dict),'linear_zoom is a video option')
                require(all(type(z.get(k)) in (int,float) and math.isfinite(z[k]) and z[k]>0 for k in ('start','end')),'Zoom endpoint sizes must be finite and positive')
            span=s.get('duration',duration(s,fps))
            require(type(span) is int and span>0 and s.get('at',0)+span<=plan['duration'],'Segment extends past timeline duration')
            for fade in ('fade_in','fade_out'):
                require(type(s.get(fade,0)) is int and 0<=s.get(fade,0)<=span,'Fade must be integer frames within the segment')
            require(s.get('fade_in',0)+s.get('fade_out',0)<=span,'Combined fades exceed segment duration')
    require(type(plan.get('subtitle_track',1)) is int and plan.get('subtitle_track',1)>0,
            'subtitle_track must be a positive integer')
    for s in plan.get('subtitles',[]):
        require(type(s['start']) is int and type(s['end']) is int and 0<=s['start']<s['end'],'Subtitle interval invalid')
        require(isinstance(s.get('text'),str) and s['text'].strip(),'Empty subtitle')
        require(s['end']<=plan['duration'],'Subtitle extends past timeline duration')
    subs=plan.get('subtitles',[])
    require(all(subs[i]['end']<=subs[i+1]['start'] for i in range(len(subs)-1)),'Subtitles must be ordered and non-overlapping')
    if 'style_contract' in plan:
        from style_contract import validate_style_contract
        validate_style_contract(plan)
    if 'sound_story' in plan:
        from sound_story import validate_sound_story
        validate_sound_story(plan,required=True)
    return plan


def normalized_script_title(title):
    return title.strip()


def script_registry_key(registry,title):
    """Respect exact new titles while locating only legacy normalized bindings."""
    title=normalized_script_title(title)
    titles=registry.get('titles',{})
    if title in titles:return title
    legacy=' '.join(unicodedata.normalize('NFKC',title).split())
    row=titles.get(legacy)
    if (row and row.get('project','').startswith('AUTOEDIT_') and
            row.get('naming_contract')!='script-title-episode-number-v1'):
        return legacy
    return title


def script_binding(registry,title):
    return registry.get('titles',{}).get(script_registry_key(registry,title))


def default_project_registry():
    base=Path(os.environ.get('LOCALAPPDATA') or (Path.home()/'AppData'/'Local'))
    return base/'DramaAutoEditPlugin'/'state'/'script-projects.json'


def load_project_registry(path):
    path=Path(path)
    registry=read_json(path) if path.is_file() else {'schema_version':1,'titles':{}}
    require(registry.get('schema_version')==1 and isinstance(registry.get('titles'),dict),
            'Invalid script project registry')
    return registry


def project_library_identity(pm):
    """Record stable native database/folder fields when this Resolve exposes them."""
    result={}
    database=getattr(pm,'GetCurrentDatabase',None)
    if callable(database):
        value=database()
        if isinstance(value,dict):
            result['database']={k:value[k] for k in ('DbType','DbName','IpAddress') if k in value}
    folder=getattr(pm,'GetCurrentFolder',None)
    if callable(folder):
        value=folder()
        if isinstance(value,str):
            result['folder']=value
    return result


def require_script_library_identity(library):
    refuse_unless(isinstance(library.get('database'),dict) and bool(library['database']) and
                  isinstance(library.get('folder'),str),
                  'Native database/folder identity is unsupported; skip script project writes',
                  'native_library_identity_unsupported',{'status':'unsupported','action':'skip'})


def effective_project(plan, registry=None, allow_split=False):
    """Use the registered script project, then the first plan's explicit project."""
    if not plan.get('script_title') or allow_split:
        return plan['project']
    title=normalized_script_title(plan['script_title'])
    binding=script_binding(registry or {},title)
    return binding['project'] if binding else validated_project_name(plan['project'])


def bind_script_project(plan, project_name, registry, registry_path, library, allow_split=False,
                        project=None,identity_evidence=None):
    if not plan.get('script_title') or allow_split:
        return
    title=script_registry_key(registry,plan['script_title'])
    titles=registry['titles']
    bound=titles.get(title)
    if bound:
        refuse_unless(bound.get('project')==project_name,
                'Script title is already bound to another project; no new project created')
        for key in ('database','folder'):
            if key in bound:
                refuse_unless(bound[key]==library.get(key),
                        'Script title is bound to another Resolve library/folder')
        if project is not None:
            identity=native_uid(project,'Project')
            refuse_unless(not bound.get('project_uid') or bound['project_uid']==identity,
                          'Registered project UID changed; preserve both projects and confirm the intended identity',
                          'project_identity_changed',{'expected_uid':bound.get('project_uid'),'actual_uid':identity})
            refuse_unless(bool(bound.get('project_uid') or identity_evidence),
                          'Legacy project binding needs a matching saved checkpoint or explicit native UID confirmation',
                          'legacy_identity_unverified',{'actual_uid':identity})
            bound.update(library,project_uid=identity)
            if identity_evidence:
                bound['identity_evidence']=identity_evidence
            write_json(registry_path,registry)
        return
    require(all(v.get('project')!=project_name for k,v in titles.items() if k!=title),
            'Project is already bound to another script title')
    titles[title]={'project':project_name,**library}
    if project is not None:
        titles[title].update(project_uid=native_uid(project,'Project'),
                             identity_evidence=identity_evidence or {'method':'initial_plan_binding'})
        if project_name==title and (identity_evidence or {}).get('method') in ('created_by_this_build','created_by_transcription'):
            titles[title]['naming_contract']='script-title-episode-number-v1'
    write_json(registry_path,registry)


def checkpoint_identity_evidence(project,checkpoint):
    """One-time legacy migration from saved content; never infer from a name alone."""
    try:
        saved=read_json(checkpoint)
    except (OSError,ValueError):
        return None
    if (not isinstance(saved,dict) or saved.get('status') not in ('built','built_with_pending') or
            saved.get('project')!=project.GetName()):
        return None
    if saved.get('project_uid') and saved['project_uid']!=native_uid(project,'Project'):
        return None
    saved_snapshot=saved.get('snapshot')
    if not isinstance(saved_snapshot,dict) or not isinstance(saved_snapshot.get('timelines'),list):
        return None
    expected=saved_snapshot['timelines']
    if not all(isinstance(row,dict) for row in expected):
        return None
    target=[row for row in expected if row.get('name')==saved.get('timeline')]
    # Some legacy checkpoints omitted the top-level timeline field.
    if not target and not saved.get('timeline') and len(expected)==1:
        target=expected
    if len(target)!=1:
        return None
    actual=snapshot(project)
    matches=[row for row in actual['timelines'] if row['name']==target[0]['name']]
    if len(matches)!=1 or not legacy_equal(timeline_content(target[0]),timeline_content(matches[0])):
        return None
    paths={item.get('path') for track in matches[0]['tracks'] for item in track['items']}
    if any(path in paths for path in actual['missing_media']):
        return None
    return {'method':'matching_saved_checkpoint','checkpoint':str(Path(checkpoint).resolve()),
            'timeline_uid':matches[0].get('uid') or native_uid(named_timelines(project,target[0]['name'])[0],'Timeline')}


def project_identity_evidence(project,plan,registry,checkpoint=None,identity_checkpoint=None,
                              adopt_project_uid=None):
    binding=script_binding(registry,plan.get('script_title',''))
    identity=native_uid(project,'Project')
    if binding and binding.get('project_uid'):
        refuse_unless(binding['project_uid']==identity,'Registered project UID changed; no edit performed',
                      'project_identity_changed',{'expected_uid':binding['project_uid'],'actual_uid':identity})
        return {'method':'registered_uid'}
    if adopt_project_uid is not None:
        refuse_unless(adopt_project_uid==identity,'Confirmed project UID does not match the opened project',
                      'project_identity_changed',{'expected_uid':adopt_project_uid,'actual_uid':identity})
        return {'method':'explicit_native_uid_confirmation'}
    # Search only the task/adjacent episode checkpoint folders, not the library
    # or every user directory. Explicit evidence remains available for old layouts.
    candidates=[]
    for value in (identity_checkpoint,checkpoint):
        if value:
            candidates.append(Path(value))
    if binding and binding.get('identity_checkpoint'):
        candidates.append(Path(binding['identity_checkpoint']))
    if checkpoint:
        base=Path(checkpoint).parent
        candidates.extend(sorted(base.glob('*.json')))
        candidates.extend(sorted(base.parent.glob('*/*checkpoint*.json')))
        candidates.extend(sorted(base.parent.glob('*checkpoint*.json')))
    seen=set()
    for candidate in candidates[:256]:
        key=str(candidate.resolve())
        try: eligible=candidate.is_file() and candidate.stat().st_size<=8*1024*1024
        except OSError: eligible=False
        if key in seen or not eligible:
            continue
        seen.add(key)
        evidence=checkpoint_identity_evidence(project,candidate)
        if evidence:
            return evidence
    raise EpisodeConflict('Existing project identity could not be proved from saved evidence; preserve this project and inspect its UID through the native API',
                          'legacy_identity_unverified' if binding else 'unregistered_project_conflict',{'project':project.GetName(),'actual_uid':identity,
                          'inspection_command':'inspect-identity','confirmation_option':'--adopt-project-uid',
                          'evidence_option':'--identity-checkpoint'})


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def execution_plan_digest(plan):
    """Only fields which the native builder uses to construct timeline content."""
    keys=('schema_version','timeline','fps','width','height','duration','video','audio',
          'subtitles','subtitle_track','timeline_template','style_contract','track_names','markers','audio_normalization',
          'quality_delivery','native_snapshot_scope')
    content={key:plan[key] for key in keys if key in plan}
    if isinstance(content.get('audio'),list):
        # A documented explanation changes the ledger evidence, never the
        # append/gain/fade/source operation. Keep every other segment field.
        content['audio']=[{key:value for key,value in row.items() if key!='reuse_reason'}
                          if isinstance(row,dict) else row for row in content['audio']]
    return plan_digest(content)


def matching_edit_plan(state,plan):
    return state.get('plan_sha256')==plan_digest(plan) or (
        state.get('status') in ('built','built_with_pending') and
        state.get('execution_plan_sha256')==execution_plan_digest(plan))


def named_timelines(project,name):
    result=[]
    for n in range(1,project.GetTimelineCount()+1):
        timeline=project.GetTimelineByIndex(n)
        if timeline.GetName()==name:
            result.append(timeline)
    return result


def checked_existing_timeline(project,plan,checkpoint,project_name,resolve=None):
    """Reruns may reuse only a native timeline matching the completed checkpoint."""
    matches=named_timelines(project,plan['timeline'])
    refuse_unless(len(matches)<=1,'Duplicate native timeline name requires manual reconciliation')
    if not matches:
        return None
    refuse_unless(checkpoint.is_file(),'Timeline already exists without a build checkpoint; no append performed')
    state=read_json(checkpoint)
    refuse_unless(state.get('status') in ('built','built_with_pending') and state.get('project')==project_name and
            matching_edit_plan(state,plan),
            'Timeline exists but its exact completed plan is not verified; no append performed')
    expected=[t for t in state.get('snapshot',{}).get('timelines',[]) if t.get('name')==plan['timeline']]
    refuse_unless(len(expected)==1,'Build checkpoint has no unique saved timeline evidence')
    actual_project_uid=native_uid(project,'Project')
    actual_timeline_uid=native_uid(matches[0],'Timeline')
    if state.get('episode_bin'):
        folder=check_episode_bin(project,state['episode_bin']['name'],checkpoint=state)
        check_timeline_bin_membership(matches[0],folder)
    if plan.get('audio_normalization'):
        require(project.SetCurrentTimeline(matches[0]),'Cannot activate saved audio timeline for normalization readback')
        from audio_normalization import verify_native_normalization, inspect_audio_normalization
        receipt=state.get('audio_normalization')
        report=inspect_audio_normalization(plan,receipt,actual_project_uid,actual_timeline_uid)
        refuse_unless(report['status'] in ('verified','pending'),'Saved native normalization receipt is missing or changed')
        report=verify_native_normalization(project,matches[0],plan,receipt)
        if report['status']=='pending':
            report=verify_pending_normalization_content(matches[0],plan,receipt)
        refuse_unless(report['status'] in ('verified','pending'),'Saved normalized audio differs from its native receipt')
    refuse_unless(not state.get('project_uid') or state['project_uid']==actual_project_uid,
                  'Checkpoint project UID changed; no append performed','project_identity_changed')
    refuse_unless(not state.get('timeline_uid') or state['timeline_uid']==actual_timeline_uid,
                  'Checkpoint timeline UID changed; no append performed','timeline_identity_changed')
    current=snapshot_for_plan(project,plan,state)
    actual=[t for t in current['timelines'] if t.get('name')==plan['timeline']]
    target_paths={item.get('path') for track in actual[0].get('tracks',[])
                  for item in track.get('items',[])} if len(actual)==1 else set()
    missing_target=[path for path in current['missing_media'] if path in target_paths]
    same=len(actual)==1 and (timeline_content(actual[0])==timeline_content(expected[0]) if state.get('snapshot_schema_version')==2
                            else legacy_equal(timeline_content(expected[0]),timeline_content(actual[0])))
    refuse_unless(not missing_target and len(actual)==1 and same,
            'Existing timeline differs from saved native readback or its media is missing')
    # Old snapshots cannot prove the previous enable state. All planned clips
    # must currently be enabled before upgrading such a checkpoint as complete.
    if state.get('snapshot_schema_version')!=2:
        refuse_unless(all(track.get('enabled') is True and all(item.get('enabled') is True
                          for item in track['items']) for track in actual[0]['tracks'] if track['items']),
                      'Legacy checkpoint has disabled native clips/tracks; preserve the manual state and review it',
                      'legacy_output_state_changed')
    contract=plan.get('style_contract')
    if isinstance(contract,dict):
        refuse_unless(state.get('tail_screen',{}).get('after_reopen',{}).get('status')=='verified_screen',
                'Existing tail has no saved runtime Screen verification')
        require(resolve is not None,'Resolve runtime is required to verify existing tail')
        _,item=reopened_tail_item(project,plan,contract['tail_video_index'])
        from tail_screen import inspect_tail_screen
        refuse_unless(inspect_tail_screen(resolve,item)['status']=='verified_screen',
                'Existing tail Screen mode differs from runtime constant')
    if state.get('snapshot_schema_version')!=2:
        state.update(project_uid=actual_project_uid,timeline_uid=actual_timeline_uid,
                     snapshot_schema_version=2,snapshot=current,
                     identity_migration={'method':'legacy_snapshot_and_native_readback'})
        write_json(checkpoint,state)
    if state.get('plan_sha256')!=plan_digest(plan):
        state.setdefault('evidence_revisions',[]).append({'prior_plan_sha256':state['plan_sha256'],
                                                         'plan_sha256':plan_digest(plan)})
        state['plan_sha256']=plan_digest(plan)
    state['execution_plan_sha256']=execution_plan_digest(plan)
    write_json(checkpoint,state)
    return {'status':'already_built','project':project_name,'timeline':plan['timeline'],
            'duration_frames':plan['duration'],'checkpoint':str(checkpoint)}


def project_only_marker_timelines(project):
    count=project.GetTimelineCount()
    if count==0:
        return False
    for index in range(1,count+1):
        timeline=project.GetTimelineByIndex(index)
        markers=timeline.GetMarkers()
        if not isinstance(markers,dict) or not any(
                isinstance(value,dict) and str(value.get('customData','')).startswith('autoedit:error:')
                for value in markers.values()):
            return False
        for kind in ('video','audio','subtitle'):
            for track in range(1,timeline.GetTrackCount(kind)+1):
                if timeline.GetItemListInTrack(kind,track):
                    return False
    return True


def check_project_format(project,plan,new_project):
    settings={'timelineFrameRate':str(plan['fps']),'timelineResolutionWidth':str(plan['width']),
              'timelineResolutionHeight':str(plan['height'])}
    if new_project or project.GetTimelineCount()==0 or project_only_marker_timelines(project):
        for key,value in settings.items():
            require(project.SetSetting(key,value),'Project setting failed: '+key)
    else:
        for key,value in settings.items():
            raw=project.GetSetting(key)
            try: matching=float(raw)==float(value)
            except (TypeError,ValueError): matching=False
            require(matching,'Existing script project setting differs: '+key)


def mark_timeline_failure(timeline,error,at=None,token=None,state=None):
    """An immediate operation-level marker; diagnostic lists use batch summaries."""
    from review_policy import quality_delivery,not_applicable_marker
    if quality_delivery(state or {})=='report_only':
        return not_applicable_marker()
    from safe_markers import write_marker
    token=token or hashlib.sha256(str(error).encode('utf-8')).hexdigest()[:16]
    if at is None:
        try:at=max(0,timeline.GetEndFrame()-timeline.GetStartFrame()-1)
        except Exception:at=0
    return write_marker(timeline,at,'Red','自动剪辑异常 '+token[:8],str(error)[:500],1,
                        'autoedit:error:'+token)


def record_build_issue(state,checkpoint,timeline,kind,index,at,error):
    issue={'kind':kind,'index':index,'at':at,'error':str(error),
           'marker':{'status':'pending','reason':'deferred_to_batch_end','original_at':at}}
    rows=state.setdefault('issues',[])
    defer_marker_retirement(state,[old for old in rows if (old.get('kind'),old.get('index'))==(kind,index)])
    rows[:]=[old for old in rows if (old.get('kind'),old.get('index'))!=(kind,index)]
    rows.append(issue)
    write_json(checkpoint,state)
    return issue


def flush_problem_markers(state,checkpoint,timeline):
    """One bounded set of visible markers, with an original-frame mapping per fact."""
    from safe_markers import flush_markers
    flush_markers(state,timeline,checkpoint)
    write_json(checkpoint,state)


def write_planned_markers(state,checkpoint,timeline,plan):
    from review_policy import quality_delivery,not_applicable_marker
    if quality_delivery(state)=='report_only':
        state['planned_markers']=[{'index':index,'definition':dict(marker),'marker':not_applicable_marker()}
                                  for index,marker in enumerate(plan.get('markers',[]))]
        write_json(checkpoint,state)
        return
    from safe_markers import token_for,write_marker
    stable=state.get('execution_plan_sha256',state['plan_sha256'])
    prior={row['index']:row.get('marker') for row in state.get('planned_markers',[])}
    rows=[]
    for index,marker in enumerate(plan.get('markers',[])):
        custom=token_for('planned',stable+':'+str(index))
        receipt=write_marker(timeline,marker['at'],marker.get('color','Yellow'),
            marker['name'],marker['note'],marker.get('duration',1),custom,prior.get(index))
        rows.append({'index':index,'definition':dict(marker),'marker':receipt})
        if receipt['status']!='verified':
            record_build_issue(state,checkpoint,timeline,'planned_marker',index,marker['at'],receipt.get('reason'))
    state['planned_markers']=rows
    write_json(checkpoint,state)


def check_native_media_preflight(plan,media,state,checkpoint):
    """Capture each imported/reused source once, before creating timeline content."""
    from native_media_preflight import inspect_native_media_plan
    properties={}
    for path,clip in media.items():
        try:properties[path]=clip.GetClipProperty()
        except Exception as error:properties[path]={'read_error':str(error)}
    # An already proved import failure does not prevent other executable media
    # from being checked/edited. Unknown metadata on an imported source does.
    failed_paths={str(row.get('index')) for row in state.get('issues',[]) if row.get('kind')=='media'}
    selected=dict(plan);indices={};excluded=[]
    for kind in ('video','audio'):
        selected[kind]=[];indices[kind]=[]
        for index,segment in enumerate(plan.get(kind,[])):
            if segment['path'] not in media and segment['path'] in failed_paths:
                excluded.append({'kind':kind,'index':index,'path':segment['path'],
                                 'reason':'previously_recorded_import_failure'})
            else:
                indices[kind].append(index);selected[kind].append(segment)
    records=plan.get('native_range_duration_evidence',[])
    # Only a separately measured range needs a byte identity check. Read the
    # actual imported path once; never hash the whole bin or unrelated sources.
    hashes={};hash_errors=[]
    if isinstance(records,list):
        selected['native_range_duration_evidence']=[record for record in records if not isinstance(record,dict) or
            not (record.get('path') in failed_paths and record.get('path') not in media)]
        for record in selected['native_range_duration_evidence']:
            if not isinstance(record,dict) or not isinstance(record.get('path'),str):continue
            path=record['path']
            if path in hashes:continue
            actual_props=properties.get(path,{})
            actual=actual_props.get('File Path') or path if isinstance(actual_props,dict) else path
            try:
                sha=hashlib.sha256()
                with open(actual,'rb') as handle:
                    for chunk in iter(lambda:handle.read(1024*1024),b''):sha.update(chunk)
                hashes[path]=sha.hexdigest()
            except OSError as error:hash_errors.append({'path':path,'message':str(error)})
    report=inspect_native_media_plan(selected,properties,source_hashes=hashes)
    report['current_source_hashes']=hashes
    if hash_errors:report['source_hash_read_errors']=hash_errors
    for row in report.get('sources',[])+report.get('issues',[]):
        if row.get('kind') in indices and type(row.get('index')) is int:
            row['index']=indices[row['kind']][row['index']]
    report['excluded_missing_sources']=excluded
    state['native_media_preflight']=report
    write_json(checkpoint,state)
    require(report['status']=='ready','Native media preflight '+report['status']+
            ': '+str(len(report.get('issues',[])))+' source-range findings; no timeline content created')
    require(bool(report.get('sources')) or not (plan.get('video') or plan.get('audio')),
            'No imported source is available; no timeline content created')
    return report


def checked_rounding_retry_endpoint(info,segment,bounds,delta):
    """Bound the API endpoint without confusing it with the physical last frame.

    Resolve's mixed-FPS append can treat its advertised inclusive endpoint as
    an exclusive boundary. At a proved full-source cut it needs exactly the
    native half-open out. An API request endpoint does not establish the
    readback convention. Verify it separately against the actual clocks.
    """
    endpoint=info['endFrame']+(1 if delta>0 else -1)
    require(info['startFrame']>=bounds['start'],'Frame rounding retry starts before native source bounds')
    boundary_probe=(delta>0 and segment['out']==bounds['out'] and endpoint==bounds['out'])
    require(endpoint<bounds['out'] or boundary_probe,
            'Frame rounding retry would exceed native source bounds; no clamp or retime performed')
    require(endpoint>=info['startFrame'],'Frame rounding retry would create an empty source interval')
    return endpoint,boundary_probe


def _mixed_video_clock(bounds,segment,timeline_fps):
    """Classify the intended cut before inspecting either raw endpoint."""
    from native_media_preflight import _rate
    if (bounds.get('media_kind')!='video' or bounds.get('conflicting_bounds')
            or bounds.get('native_range_duration') or not segment):
        return None
    first,stop=segment.get('in'),segment.get('out')
    low,high=bounds.get('start'),bounds.get('out')
    if (any(type(x) is not int for x in (first,stop,low,high))
            or not low<=first<stop<=high):
        return None
    source=_rate(bounds.get('fps'))
    planned=_rate(segment.get('source_fps'))
    target=_rate(25 if is_output_fps25(timeline_fps) else timeline_fps)
    if not target:
        return None
    # A rounded NTSC label is meaningful only with an independent measured
    # clock. Decimal 23.976 on both sides must stay a true decimal.
    if source and planned:
        ntsc=planned.limit_denominator(1001)
        if (ntsc.denominator==1001 and abs(ntsc-planned)<1e-9
                and (round(ntsc,3)==source or abs(ntsc-source)<1e-9)):
            source=planned=ntsc
    # A changed native or planned rate must not allow the other clock's
    # exact boundary to disappear into ordinary one-frame tolerances.
    for rate in (source,planned):
        if rate and rate!=target:
            exact=(stop-first)*target/rate
            if exact.denominator==1:
                return source,planned,target,int(exact)
    return None


def _optional_source_end_time(item):
    """Read the optional SDK time position without treating it as a frame."""
    try:
        getter=getattr(item,'GetSourceEndTime',None)
        raw=getter() if callable(getter) else None
        if raw is None:
            return None,'unavailable'
        if type(raw) in (int,float) and math.isfinite(raw) and raw>=0:
            return raw,'unit_unverified'
        return str(raw)[:100],'not_a_time'
    except (AttributeError,TypeError,ValueError,OverflowError,RuntimeError,OSError) as error:
        return None,'unavailable_'+type(error).__name__


def _check_source_times(evidence,raw_start,begin,source,low,first,stop,last):
    """Require a consistent time unit and origin across both SDK positions.

    The 21.1 stub specifies float positions, without promising a unit or
    inclusive/exclusive end. A pair of frame coordinates corroborates only
    an already exact integer start. It can never correct an early start.
    """
    evidence.update(source_start_time_raw=raw_start,source_start_seconds=None,
                    source_start_time_basis='unavailable' if raw_start is None else 'unit_unverified')
    if raw_start is None:
        return begin==first
    if type(raw_start) not in (int,float) or not math.isfinite(raw_start) or raw_start<0:
        return False
    origins=(0,low) if low else (0,)
    precision=min(1e-6,1e-4/float(source))
    origin=next((o for o in origins if abs(raw_start-float((first-o)/source))<=precision),None)
    end_available=evidence.get('source_end_time_basis')=='unit_unverified'
    raw_end=evidence.get('source_end_time_raw')
    if origin is None:
        if begin!=first or not end_available:
            return False
        for offset in origins:
            if (abs(raw_start-(first-offset))<=1e-6
                    and any(abs(raw_end-(f-offset))<=1e-6 for f in (stop,stop-1,last))):
                evidence.update(source_start_time_basis='frame_coordinate',
                                source_end_time_basis='frame_coordinate',source_time_origin_frame=offset)
                return True
        return False
    # Zero or an ambiguous unit cannot independently prove a shifted start.
    if not raw_start or source==1 or any(abs(raw_start-(first-o))<=1e-6 for o in origins):
        return begin==first
    # With a one-frame origin an absolute early start could also look like
    # the requested media-relative time. It cannot disprove drift.
    if begin!=first and abs(raw_start-float(begin/source))<=precision:
        return False
    evidence.update(source_start_seconds=raw_start,source_start_time_basis='seconds',
                    source_time_origin_frame=origin)
    if not end_available:
        return True
    # Once the start establishes seconds, an integer-looking end must not
    # switch units. Only the lower bound admits the last displayed sample.
    lower=float((min(last,stop-1)-origin)/source)
    upper=float((stop-origin)/source)
    ok=lower-precision<=raw_end<=upper+precision
    evidence.update(source_end_seconds=raw_end,source_end_time_delta_s=raw_end-upper,
                    source_end_min_s=lower,source_end_exclusive_s=upper,
                    source_end_time_basis='seconds' if ok else 'seconds_conflict')
    return ok


def _mixed_video_endpoint(item,bounds,segment,clock,begin,end,observed):
    """Prove the same source interval for either native end convention."""
    source,planned,target,exact=clock
    first,stop=segment['in'],segment['out']
    low,high=bounds['start'],bounds['out']
    end_evidence={}
    if stop==high:
        raw_time,basis=_optional_source_end_time(item)
        end_evidence=dict(source_end_time_raw=raw_time,source_end_time_basis=basis,
                          source_end_seconds=None)
        observed.update(end_evidence)
    if (not source or source!=planned or end not in (stop-1,stop) or begin<low
            or begin not in (first,first-1) or segment.get('duration',exact)!=exact):
        return None
    if 'planned_source_fps' in segment:
        from native_media_preflight import _rate
        nominal=_rate(segment['planned_source_fps'])
        if not nominal or abs(nominal-source)>=_rate('1/1000'):
            return None
    if not callable(getattr(item,'GetEnd',None)) or not callable(getattr(item,'GetStart',None)):
        return None
    duration=item.GetEnd()-item.GetStart()
    observed['timeline_duration']=duration
    if duration!=exact or duration<=0:
        return None
    last=first+((exact-1)*source//target)
    if not low<=last<stop:
        return None
    getter=getattr(item,'GetSpeed',None)
    speed=getter() if callable(getter) else None
    observed['speed']=speed
    if (not isinstance(speed,dict) or speed.get('Percentage')!=100
            or speed.get('Reverse') or speed.get('FreezeFrame')):
        return None
    getter=getattr(item,'GetSourceStartTime',None)
    raw_start=getter() if callable(getter) else None
    if not _check_source_times(end_evidence,raw_start,begin,source,low,first,stop,last):
        observed.update(end_evidence)
        return None
    return {'start':first,'end_inclusive':stop-1,'end_exclusive':stop,
            'native_start':low,'native_out':high,'mixed_rate_boundary':True,
            'endpoint_convention':'half_open_mixed_video' if end==stop else 'inclusive_video',
            'raw_start':begin,'raw_end':end,
            'media_kind':bounds['media_kind'],'planned_in':first,'planned_out':stop,
            'planned_source_fps':segment.get('planned_source_fps',segment.get('source_fps')),
            'source_fps':float(source),'timeline_fps':float(target),
            'timeline_duration':exact,'last_projected_frame':last,'speed_percentage':100,**end_evidence}


def checked_physical_source_bounds(item,bounds,*,segment=None,timeline_fps=None):
    begin=item.GetSourceStartFrame();end=item.GetSourceEndFrame()
    readable=(type(begin) in (int,float) and type(end) in (int,float) and
              math.isfinite(begin) and math.isfinite(end))
    # Standalone audio uses a sample-derived half-open source endpoint in
    # Resolve's readback. Audio cut from video follows the video's clock;
    # select by proved native media kind, never by target track.
    standalone_audio=bounds.get('media_kind')=='audio'
    if segment is not None and bounds.get('media_kind')=='video':
        require(not bounds.get('conflicting_bounds') and bounds.get('start') is not None
                and bounds.get('out') is not None and bounds['start']<=segment['in']<segment['out']<=bounds['out'],
                'Planned video source range is outside proved physical bounds')
    observed={}
    clock=(_mixed_video_clock(bounds,segment,timeline_fps)
           if segment and segment.get('out')==bounds['out'] else None)
    if clock and readable:
        confirmed=_mixed_video_endpoint(item,bounds,segment,clock,begin,end,observed)
        if confirmed is not None:
            return confirmed
    # A failed proof at an exact mixed-rate EOF must never fall through to
    # the ordinary acceptance rule, including an inclusive final frame.
    valid=not clock and readable and bounds['start']<=begin and (
        begin<end<=bounds['out'] if standalone_audio else begin<=end<bounds['out'])
    if not valid:
        if segment is not None:
            observed.update(path=segment.get('path'),planned_in=segment.get('in'),planned_out=segment.get('out'),
                            source_fps=bounds.get('fps'),timeline_fps=timeline_fps,
                            planned_source_fps=segment.get('planned_source_fps',segment.get('source_fps')))
        message=('Native mixed-rate source clock, duration or playback state differs from plan: '
                 if clock and readable and (bounds['start']<=begin<=end<bounds['out']
                                            or observed.get('source_end_time_basis')=='seconds_conflict')
                 else 'Native appended source readback exceeds proved physical source bounds: ')
        raise RuntimeError(message+
            str({'start':begin,'end':end,'native_start':bounds['start'],'native_out':bounds['out'],
                 'media_kind':bounds.get('media_kind','video'),**observed}))
    result={'start':begin,'end_inclusive':end-1 if standalone_audio else end,
            'native_start':bounds['start'],'native_out':bounds['out'],
            'endpoint_convention':'half_open_audio' if standalone_audio else 'inclusive_video'}
    if standalone_audio:result['end_exclusive']=end
    return result


def checked_measured_range(item,segment,bounds):
    """A measured range allows no source drift or retime on a later append."""
    physical=checked_physical_source_bounds(item,bounds)
    require(physical['start']==segment['in'] and physical['end_inclusive']==segment['out']-1,
            'Native measured-range physical source readback differs; no clamp or retime performed')
    require(item.GetEnd()-item.GetStart()==bounds['native_range_duration']['duration'],
            'Native measured-range timeline duration differs')
    speed=item.GetSpeed()
    require(isinstance(speed,dict) and speed.get('Percentage')==100,
            'Native measured-range speed must remain 100%')
    return physical


def duration(s,fps):
    return math.floor((s['out']-s['in'])*fps/s['source_fps']+1e-7)


def apply_checked_fades(item,segment):
    expected={'FadeIn':segment.get('fade_in',0),'FadeOut':segment.get('fade_out',0)}
    require(item.SetFades(expected),'Fade failed')
    actual=item.GetFades()
    require(isinstance(actual,dict) and all(type(actual.get(k)) in (int,float) and
            math.isfinite(actual[k]) and abs(actual[k]-v)<0.01 for k,v in expected.items()),
            'Fade readback failed; the requested music transition was not verified')
    return actual


def srt_time(frame,fps):
    ms=round(frame*1000/fps); sec,ms=divmod(ms,1000); mins,sec=divmod(sec,60); hour,mins=divmod(mins,60)
    return f'{hour:02}:{mins:02}:{sec:02},{ms:03}'


def all_clips(folder):
    yield from folder.GetClipList() or []
    for sub in folder.GetSubFolderList() or []:yield from all_clips(sub)


def _snapshot_timeline(p,t,referenced):
    require(p.SetCurrentTimeline(t),'Cannot activate timeline for authoritative snapshot')
    row={'name':t.GetName(),'uid':native_uid(t,'Timeline'),'start':t.GetStartFrame(),'end':t.GetEndFrame(),'settings':t.GetSettings(),'markers':t.GetMarkers(),'tracks':[]}
    for kind in ('video','audio','subtitle'):
        for idx in range(1,t.GetTrackCount(kind)+1):
            try:
                track_enabled=t.GetIsTrackEnabled(kind,idx)
            except Exception:
                if kind!='subtitle': raise
                track_enabled=None
            track={'kind':kind,'index':idx,'name':t.GetTrackName(kind,idx),'enabled':track_enabled if type(track_enabled) is bool else None,'items':[]}
            for i in t.GetItemListInTrack(kind,idx) or []:
                c=i.GetMediaPoolItem()
                if referenced is not None and c:
                    referenced.setdefault(native_uid(c,'Media clip'),c)
                try:
                    enabled=i.GetClipEnabled()
                except Exception:
                    if kind!='subtitle': raise
                    enabled=None
                if kind!='subtitle':
                    require(type(enabled) is bool,'Native clip enabled state is unreadable')
                elif type(enabled) is not bool:
                    enabled=None
                item_row={'name':i.GetName(),'uid':native_uid(i,'Timeline item'),'enabled':enabled,'type':i.GetType(),'start':i.GetStart(),'end':i.GetEnd(),
                    'source_start':i.GetSourceStartFrame(),'source_end':i.GetSourceEndFrame(),
                    'path':c.GetClipProperty('File Path') if c else None,'properties':i.GetProperties(),'fades':i.GetFades(),'speed':i.GetSpeed()}
                if kind=='audio':
                    mapping=i.GetSourceAudioChannelMapping()
                    require(isinstance(mapping,str),'Native audio channel mapping is unreadable')
                    item_row['source_audio_channel_mapping']=mapping
                if kind=='video' and i.GetFusionCompCount():
                    from fusion_zoom import read_zoom_evidence
                    item_row['fusion']=read_zoom_evidence(i,timeline_fps=timeline_frame_rate(t))
                track['items'].append(item_row)
            row['tracks'].append(track)
    return row


def _snapshot_media(clips):
    rows=[]
    for clip in clips:
        props=clip.GetClipProperty();path=props.get('File Path','')
        rows.append({'name':clip.GetName(),'path':path,'exists':Path(path).is_file() if path else None,'properties':props})
    return rows


def snapshot(p,*,timeline_names=None,include_media=True):
    """Deep-read all content by default; explicit scopes never claim project completeness.

    Scoped reads only enumerate other timeline names, and restore the active
    timeline even when a native field is unreadable. Full legacy reads retain
    their original all-media/all-timeline contract and result shape.
    """
    scoped=timeline_names is not None
    if scoped:
        require(isinstance(timeline_names,(list,tuple)) and timeline_names and
                all(isinstance(name,str) and name.strip() for name in timeline_names) and
                len(set(timeline_names))==len(timeline_names),'Snapshot needs unique nonempty timeline names')
    require(type(include_media) is bool,'Snapshot include_media must be boolean')
    require(scoped or include_media,'Reference-only media requires an explicit timeline scope')
    result={'project':p.GetName(),'project_uid':native_uid(p,'Project'),'timelines':[],'media':[]}
    original=p.GetCurrentTimeline() if scoped else None
    if scoped:
        require(original is not None,'Scoped snapshot needs a readable active timeline to restore')
    candidates=[p.GetTimelineByIndex(n) for n in range(1,p.GetTimelineCount()+1)]
    if scoped:
        chosen=[]
        for name in timeline_names:
            matches=[t for t in candidates if t.GetName()==name]
            require(len(matches)==1,'Scoped snapshot target missing or duplicated: '+name)
            chosen.append(matches[0])
        result['snapshot_scope']={'kind':'selected_timelines','timeline_names':list(timeline_names),
            'media_scope':'project_pool' if include_media else 'referenced_by_selected_timelines',
            'complete_project':False}
    else:
        chosen=candidates
    referenced={} if not include_media else None
    try:
        if include_media:
            result['media']=_snapshot_media(all_clips(p.GetMediaPool().GetRootFolder()))
        for timeline in chosen:
            result['timelines'].append(_snapshot_timeline(p,timeline,referenced))
        if referenced is not None:
            result['media']=_snapshot_media(referenced.values())
    finally:
        if scoped and original is not None:
            require(p.SetCurrentTimeline(original),'Cannot restore active timeline after scoped snapshot')
    result['missing_media']=[m['path'] for m in result['media'] if m['path'] and not m['exists']]
    result['fusion_issues']=[{'timeline':t['name'],'item':i['name'],'evidence':i['fusion']}
        for t in result['timelines'] for tr in t['tracks'] for i in tr['items']
        if i.get('fusion') and i['fusion'].get('status')!='verified_zoom_graph']
    return json.loads(json.dumps(result,ensure_ascii=False))


def snapshot_for_plan(project,plan,state=None):
    """Use a bounded episode read only when its accepted plan explicitly requests it."""
    scope=plan.get('native_snapshot_scope','full_project')
    require(scope in ('full_project','current_timeline'),'Unknown native_snapshot_scope')
    if state is not None:
        prior=state.get('native_snapshot_scope','full_project')
        require(prior==scope,'Native snapshot contract changed; explicit migration required')
    started=time.monotonic()
    result=(snapshot(project,timeline_names=[plan['timeline']],include_media=False)
            if scope=='current_timeline' else snapshot(project))
    if state is not None:
        state['native_snapshot_scope']=scope
        state['native_snapshot_timing']={'elapsed_seconds':round(time.monotonic()-started,6),
            'scope':scope,'timeline_count':len(result.get('timelines',[])),'media_count':len(result.get('media',[]))}
    return result


def reopened_tail_item(project,plan,tail_index):
    matches=named_timelines(project,plan['timeline'])
    require(len(matches)==1,'Saved tail timeline missing or duplicated on reopen')
    timeline=matches[0]
    require(project.SetCurrentTimeline(timeline),'Cannot select saved tail timeline')
    segment=plan['video'][tail_index]
    expected_start=timeline.GetStartFrame()+segment.get('at',0)
    expected_end=expected_start+segment.get('duration',duration(segment,plan['fps']))
    expected_path=os.path.normcase(os.path.normpath(segment['path'])).casefold()
    found=[]
    for item in timeline.GetItemListInTrack('video',segment.get('track',1)) or []:
        clip=item.GetMediaPoolItem()
        actual_path=clip.GetClipProperty('File Path') if clip else ''
        if (item.GetStart()==expected_start and item.GetEnd()==expected_end and
                os.path.normcase(os.path.normpath(actual_path)).casefold()==expected_path and
                abs(item.GetSourceStartFrame()-segment['in'])<=1):
            found.append(item)
    require(len(found)==1,'Saved tail item is missing or ambiguous on reopen')
    return timeline,found[0]


def native_video_rows(timeline,plan=None):
    """Read actual edited sources, not merely imported media-pool candidates."""
    rows=[]
    planned={}
    if plan:
        for part in plan.get('video',()):
            key=(part.get('track',1),part.get('at',0),os.path.normcase(os.path.normpath(part['path'])))
            planned[key]=part if key not in planned else None
    for track in range(1,timeline.GetTrackCount('video')+1):
        for item in timeline.GetItemListInTrack('video',track) or []:
            try:
                require(timeline.GetIsTrackEnabled('video',track) is True,
                        'Edited video track is disabled; it is not visible coverage')
                require(item.GetClipEnabled() is True,
                        'Edited video clip is disabled; it is not visible coverage')
                clip=item.GetMediaPoolItem()
                if not clip:
                    continue
                try: properties=clip.GetClipProperty() if planned else None
                except TypeError: properties=None
                path=(properties.get('File Path') if isinstance(properties,dict) else None) or clip.GetClipProperty('File Path')
                at=item.GetStart()-timeline.GetStartFrame()
                part=planned.get((track,at,os.path.normcase(os.path.normpath(path)))) if planned and path else None
                facts=None
                if part and isinstance(properties,dict):
                    from native_media_preflight import _source_facts,match_native_range_duration
                    facts=_source_facts(properties)
                if facts and facts['media_kind']=='video' and facts['out'] is not None:
                    fps=plan.get('fps')
                    facts['native_range_duration']=match_native_range_duration(
                        part,fps,plan.get('native_range_duration_evidence',[]))
                    proof=checked_physical_source_bounds(item,facts,segment=part,timeline_fps=fps)
                    begin,end=proof['start'],proof['end_inclusive']
                    # The same mixed-rate tick also occurs inside media.
                    # Do not credit an extra frame of card coverage there.
                    clock=_mixed_video_clock(facts,part,fps) if end==part.get('out') and end<facts['out'] else None
                    if clock:
                        interior=_mixed_video_endpoint(item,facts,part,clock,begin,end,{})
                        if interior:
                            begin,end=interior['start'],interior['end_inclusive']
                else:
                    begin,end=item.GetSourceStartFrame(),item.GetSourceEndFrame()
                rows.append({'clip':clip,'path':path,'in':begin,'out':end+1,'at':at,'track':track})
            except Exception as error:
                rows.append({'read_error':str(error),'at':0,'track':track})
    return rows


def check_expected_fusion(project,timeline,plan,state,checkpoint,phase):
    """Validate every planned comp, including a comp that disappeared on save."""
    from fusion_zoom import read_zoom_evidence,validate_linear_values,validate_persistence_binding
    reports=[]
    for index,segment in enumerate(plan.get('video',[])):
        if not segment.get('linear_zoom'):
            continue
        try:
            _,item=reopened_tail_item(project,plan,index)
            report=read_zoom_evidence(item,timeline_fps=timeline_frame_rate(timeline),
                                      expected_source_fps=segment.get('source_fps'),
                                      expected_source_range=[segment['in'],segment['out']])
            reports.append({'index':index,'report':report})
            require(report.get('status')=='verified_zoom_graph',
                    'Expected editable Fusion zoom is missing, ambiguous, or has invalid source/graph: '+str(index))
            comps=report.get('compositions',[])
            require(len(comps)==1,'Expected exactly one editable Fusion zoom composition')
            zoom=segment['linear_zoom']
            validate_linear_values(comps[0].get('size_values',[]),zoom['start'],zoom['end'])
            require(comps[0].get('duration_frames')==segment.get('duration',duration(segment,plan['fps'])),
                    'Fusion duration changed after persistence')
            prior=next((row.get('report',{}).get('imported_graph') for row in state.get('fusion_zoom',[])
                        if row.get('kind')=='video' and row.get('index')==index),None)
            if prior and prior.get('native_timebase'):
                validate_persistence_binding(prior,comps[0])
        except Exception as error:
            record_build_issue(state,checkpoint,timeline,'fusion_zoom',phase+':'+str(index),segment.get('at',0),error)
    state.setdefault('fusion_zoom_checks',{})[phase]=reports
    write_json(checkpoint,state)


def empty_marker_signature(timeline):
    for kind in ('video','audio','subtitle'):
        for index in range(1,timeline.GetTrackCount(kind)+1):
            if timeline.GetItemListInTrack(kind,index):
                return None
    # JSON normalisation makes numeric marker keys stable across persistence.
    return json.loads(json.dumps({'uid':native_uid(timeline,'Timeline'),'name':timeline.GetName(),
        'start':timeline.GetStartFrame(),'end':timeline.GetEndFrame(),
        'tracks':{kind:timeline.GetTrackCount(kind) for kind in ('video','audio','subtitle')},
        'markers':timeline.GetMarkers() or {}},sort_keys=True))


def owned_marker_timeline(project,plan,registry):
    binding=(script_binding(registry,plan.get('script_title','')) or {})
    receipt=binding.get('marker_timelines',{}).get(plan['timeline'])
    if not receipt:
        return None
    matches=named_timelines(project,plan['timeline'])
    if not matches:
        return None
    refuse_unless(len(matches)==1 and receipt.get('project_uid')==native_uid(project,'Project') and
                  empty_marker_signature(matches[0])==receipt.get('signature'),
                  'Owned marker placeholder was changed; preserve it for review','marker_placeholder_changed')
    return matches[0]


def inspect_execution_timing(plan,required=None,native_fps=None):
    from plan_timing import inspect_execution_timing as inspect
    return inspect(plan,required=required,native_fps=native_fps)


def check_timing_before_edit(plan,native_fps=None):
    report=inspect_execution_timing(plan,native_fps=native_fps)
    refuse_unless(not report.get('issues'),'; '.join(row.get('message',str(row)) for row in report.get('issues',[])),
                  'execution_timing_invalid',{'issues':report.get('issues',[])})
    return report


def check_timeline_super_scale(timeline,state,checkpoint,phase,apply=False):
    """Check every used media item; an individual failure never skips later items."""
    from super_scale import apply_default_480p_super_scale,verify_default_480p_super_scale
    reports=[]; seen=set(); eligible=False
    try:
        rows=native_video_rows(timeline)
    except Exception as error:
        record_build_issue(state,checkpoint,timeline,'super_scale',phase,0,error)
        return False
    for index,row in enumerate(rows):
        key='item:'+str(index)
        report=None
        try:
            require('read_error' not in row,row.get('read_error'))
            clip=row['clip']
            key=clip.GetUniqueId()
            if key in seen:
                continue
            seen.add(key)
            operation=apply_default_480p_super_scale if apply else verify_default_480p_super_scale
            report=operation(clip)
            eligible=eligible or bool(report.get('classification',{}).get('eligible'))
            require(not report.get('requires_review'),
                    'Source resolution needs 480P classification review: '+str(row['path']))
        except Exception as error:
            report=report or getattr(error,'report',{})
            eligible=eligible or bool(report.get('classification',{}).get('eligible'))
            record_build_issue(state,checkpoint,timeline,'super_scale',phase+':'+str(key),row['at'],error)
        reports.append({'path':row.get('path'),'report':report})
    state.setdefault('super_scale_checks',{})[phase]=reports
    write_json(checkpoint,state)
    return eligible


def check_card_coverage(plan,timeline,state,checkpoint):
    from card_coverage import inspect_card_coverage
    try:
        actual=[{key:value for key,value in row.items() if key!='clip'}
                for row in native_video_rows(timeline,plan)]
        for index,row in enumerate(actual):
            if 'read_error' in row:
                record_build_issue(state,checkpoint,timeline,'card_coverage','readback:'+str(index),0,row['read_error'])
        report=inspect_card_coverage(plan,actual_video=actual)
        # Older executors stored this explicitly local trim warning as a hard
        # issue. Retire only those identified old rows; unrelated coverage
        # failures and readback failures must retain their existing semantics.
        local_codes={'card_cut_inside_word'}
        old_local_details={index:'; '.join(str(value) for value in
                           (issue.get('group'),issue.get('path'),issue['message']) if value)
                           for index,issue in enumerate(state.get('card_coverage',{}).get('issues',[]))
                           if issue.get('code') in local_codes and isinstance(issue.get('message'),str)}
        retired=[row for row in state.get('issues',[]) if row.get('kind')=='card_coverage'
                 and row.get('index') in old_local_details
                 and row.get('error')==old_local_details[row['index']]]
        defer_marker_retirement(state,retired)
        state.setdefault('issues',[])[:]=[row for row in state.get('issues',[]) if row not in retired]
        state['card_coverage']=report
        replace_pending_report(state,checkpoint,timeline,'card_coverage',
                               {'pending':[issue for issue in report['issues'] if issue.get('code') in local_codes]})
        for index,issue in enumerate(report['issues']):
            if issue.get('code') in local_codes:continue
            detail='; '.join(str(value) for value in (issue.get('group'),issue.get('path'),issue['message']) if value)
            record_build_issue(state,checkpoint,timeline,'card_coverage',index,issue.get('at',0),
                               detail)
        write_json(checkpoint,state)
    except Exception as error:
        record_build_issue(state,checkpoint,timeline,'card_coverage','readback',0,error)


def check_subtitle_coverage(plan,timeline,state,checkpoint):
    """Compare against independent adopted-dialogue evidence, never the SRT itself."""
    from subtitle_coverage import inspect_subtitle_coverage
    try:
        report=inspect_subtitle_coverage(plan,required=True)
        require(isinstance(report,dict) and report.get('status') in ('verified','pending','not_required'),
                'Independent subtitle coverage report is unreadable')
        require(report.get('status')!='not_required','Native edits require independent subtitle evidence')
        require(report.get('status')!='pending' or report.get('issues'),
                'Independent subtitle evidence is pending without a diagnostic')
    except Exception as error:
        report={'status':'pending','issues':[{'code':'subtitle_evidence_unreadable',
                'message':str(error),'at':0}]}
    state['subtitle_coverage']=report
    replace_pending_report(state,checkpoint,timeline,'subtitle_coverage',
                           {'pending':report.get('issues',[])})
    write_json(checkpoint,state)
    return report


def inspect_native_subtitles(timeline,plan):
    """Read only the intended track; unexpected visible tracks are separate issues."""
    target=plan.get('subtitle_track',1)
    expected=plan.get('subtitles',[])
    report={'status':'verified','track':target,'expected_count':len(expected),
            'actual_count':None,'issues':[],'items':[]}
    def issue(code,message,at=0,severity='error'):
        report['issues'].append({'code':code,'message':message,'at':at,'severity':severity})
    try:
        count=timeline.GetTrackCount('subtitle')
        require(type(count) is int and count>=0,'Native subtitle track count is unreadable')
        origin=timeline.GetStartFrame()
        require(type(origin) in (int,float),'Native subtitle timecode origin is unreadable')
        if target>count:
            report['actual_count']=0
            if expected:
                issue('subtitle_track_missing','The planned subtitle track is missing')
        else:
            raw=timeline.GetItemListInTrack('subtitle',target)
            require(isinstance(raw,(list,tuple)), 'Native subtitle item list is unreadable')
            actual=sorted(raw,key=lambda item:item.GetStart())
            report['actual_count']=len(actual)
            if expected or actual:
                try:
                    enabled=timeline.GetIsTrackEnabled('subtitle',target)
                    report['track_enabled']=enabled if type(enabled) is bool else None
                    require(type(enabled) is bool,'Native subtitle track enabled state is unreadable')
                    if not enabled:
                        issue('subtitle_track_disabled','The planned subtitle track is disabled')
                except Exception as error:
                    issue('subtitle_track_enable_unverified',str(error),severity='pending')
            if len(actual)!=len(expected):
                issue('subtitle_count_mismatch',f'Planned subtitle count {len(expected)} differs from native target-track count {len(actual)}')
            for index,item in enumerate(actual):
                at=0
                try:
                    at=item.GetStart()-origin
                    end=item.GetEnd()-origin
                    text=item.GetName().replace('\u2028','\n').replace('\r\n','\n')
                    row={'index':index,'text':text,'start':at,'end':end}
                    report['items'].append(row)
                    try:
                        enabled=item.GetClipEnabled()
                        row['enabled']=enabled if type(enabled) is bool else None
                        require(type(enabled) is bool,'Native subtitle item enabled state is unreadable')
                        if not enabled:
                            issue('subtitle_item_disabled',f'Subtitle {index+1} is disabled',at)
                    except Exception as error:
                        issue('subtitle_item_enable_unverified',f'Subtitle {index+1}: {error}',at,'pending')
                    if index<len(expected):
                        planned=expected[index]
                        wanted=planned['text'].replace('\u2028','\n').replace('\r\n','\n')
                        if text!=wanted:
                            issue('subtitle_text_mismatch',f'Subtitle {index+1} text differs from the plan',planned['start'])
                        if abs(at-planned['start'])>1 or abs(end-planned['end'])>1:
                            issue('subtitle_time_mismatch',f'Subtitle {index+1} timing differs by more than one frame',planned['start'])
                except Exception as error:
                    issue('subtitle_item_unreadable',f'Subtitle {index+1}: {error}',at,'pending')
        for index in range(1,count+1):
            if index==target:
                continue
            try:
                other=timeline.GetItemListInTrack('subtitle',index)
                require(isinstance(other,(list,tuple)),'Additional subtitle track item list is unreadable')
                if other:
                    enabled=timeline.GetIsTrackEnabled('subtitle',index)
                    require(type(enabled) is bool,'Additional subtitle track enabled state is unreadable')
                    if enabled:
                        issue('unexpected_visible_subtitle_track',f'Unexpected enabled subtitle track {index} contains {len(other)} items')
            except Exception as error:
                issue('extra_subtitle_track_unverified',str(error),severity='pending')
    except Exception as error:
        issue('native_subtitles_unreadable',str(error),severity='pending')
    if report['issues']:
        report['status']='failed' if any(row['severity']=='error' for row in report['issues']) else 'pending'
    return report


def check_native_subtitles(timeline,plan,state,checkpoint,phase):
    report=inspect_native_subtitles(timeline,plan)
    state.setdefault('native_subtitle_checks',{})[phase]=report
    source='subtitle_native:'+phase
    replace_pending_report(state,checkpoint,timeline,source,
                           {'pending':[row for row in report['issues'] if row['severity']=='pending']})
    for index,row in enumerate(report['issues']):
        if row['severity']=='error':
            record_build_issue(state,checkpoint,timeline,'subtitles',phase+':'+str(index),
                               row.get('at',0),row['code']+': '+row['message'])
    write_json(checkpoint,state)
    return report


def check_music_usage(project, timeline, manager, plan, state, checkpoint):
    """Record only saved, native-verified music; reuse warnings never recut a show."""
    # Legacy plans without a script identity cannot own a cross-episode ledger.
    if not plan.get('script_title'):
        return
    from music_reuse import audit_plan, record_plan
    state.setdefault('pending_checks',[])[:]=[row for row in state.get('pending_checks',[])
                                             if row.get('source')!='music_usage']
    stage='ledger'
    try:
        audio=plan.get('audio',[])
        require(isinstance(audio,list) and all(isinstance(s,dict) for s in audio),
                'Cannot record music usage from an unreadable audio collection')
        music=[s for s in audio if s.get('role')=='music']
        report=audit_plan(plan)
        state['music_usage']=report
        replace_pending_report(state,checkpoint,timeline,'music_usage',report)
        # Mark suggestions separately from failed edit operations. A deliberately
        # recurring theme can be retained without making an otherwise built edit fail.
        replace_warning_report(state,'music_usage',report.get('warnings',[])+report.get('errors',[]))
        evidence=[]
        stage='native_verification'
        origin=timeline.GetStartFrame()
        # Clearing a previous episode's music is a real update too. Before an
        # empty replacement, prove that all native audio equals the explicitly
        # classified non-music plan, so unknown manual music is not forgotten.
        verify_segments=music
        if not music:
            require(all(s.get('role') in ('original','sfx','tail') for s in audio),
                    'Cannot clear music usage while audio roles are unknown')
            actual_count=sum(len(timeline.GetItemListInTrack('audio',index) or [])
                             for index in range(1,timeline.GetTrackCount('audio')+1))
            require(actual_count==len(audio),'Cannot clear music usage: native audio differs from plan')
            verify_segments=audio
        for segment in verify_segments:
            expected_path=os.path.normcase(os.path.normpath(segment['path'])).casefold()
            matches=[]
            for item in timeline.GetItemListInTrack('audio',segment.get('track',1)) or []:
                clip=item.GetMediaPoolItem()
                path=clip.GetClipProperty('File Path') if clip else ''
                if (os.path.normcase(os.path.normpath(path)).casefold()==expected_path and
                        item.GetStart()==origin+segment['at'] and
                        item.GetEnd()-item.GetStart()==segment.get('duration',duration(segment,plan['fps'])) and
                        abs(item.GetSourceStartFrame()-segment['in'])<=1 and
                        abs(item.GetSourceEndFrame()-segment['out'])<=1):
                    matches.append(item)
            require(len(matches)==1,'Music usage not recorded: actual source range differs for '+str(segment.get('cue_id')))
            item=matches[0]
            require(timeline.GetIsTrackEnabled('audio',segment.get('track',1)) is True and
                    item.GetClipEnabled() is True,
                    'Music usage not recorded: planned audio track or clip is disabled')
            if segment.get('role')=='music':
                evidence.append({'cue_id':segment.get('cue_id'),'path':segment['path'],
                    'source_start':item.GetSourceStartFrame(),'source_end':item.GetSourceEndFrame(),
                    'start':item.GetStart(),'end':item.GetEnd()})
        stage='native_save'
        require(manager.SaveProject(),'Cannot save music usage checks')
        stage='ledger'
        recorded=record_plan(plan,native_evidence={'saved':True,'verified':True,
            'project':project.GetName(),'timeline':timeline.GetName(),'cues':evidence})
        # Keep marker receipts from the first audit as part of the checkpoint.
        recorded['marker_checks']=report.get('warnings',[])+report.get('errors',[])
        state['music_usage']=recorded
        replace_pending_report(state,checkpoint,timeline,'music_usage',recorded)
        for index,error in enumerate(recorded.get('errors',[])):
            error=error if isinstance(error,dict) else {'message':str(error)}
            pending_check(state,checkpoint,timeline,'music_usage','error:'+str(error.get('code',index)),
                          error.get('message','Music ledger record needs review'),error.get('at',error.get('where',0)))
        if recorded.get('recorded') is False:
            if not recorded.get('errors'):
                pending_check(state,checkpoint,timeline,'music_usage','not_recorded',
                              'Actual music usage has not been committed to its ledger')
    except Exception as error:
        from review_policy import quality_delivery,not_applicable_marker
        report_only=quality_delivery(state)=='report_only'
        save_field='project_saved' if report_only else 'marker_saved'
        state['music_usage']={'status':'pending','recorded':False,'error':str(error),
            'marker':not_applicable_marker() if report_only else {'status':'pending','reason':'deferred_to_batch_end'}}
        try: state['music_usage'][save_field]=bool(manager.SaveProject())
        except Exception: state['music_usage'][save_field]=False
        if stage in ('native_verification','native_save'):
            record_build_issue(state,checkpoint,timeline,'music_usage',stage,0,error)
        else:
            pending_check(state,checkpoint,timeline,'music_usage','ledger_pending',
                          '配乐使用记录待完成：'+str(error))
        if not state['music_usage'][save_field]:
            record_build_issue(state,checkpoint,timeline,'music_usage','failure_save' if report_only else 'marker_save',0,
                               'Project could not be saved after music usage failure' if report_only else
                               'Music usage failure marker could not be saved')
    write_json(checkpoint,state)


def emotion_sfx_pending_report(report):
    """Metadata/ledger errors remain visible review work, never silent success."""
    pending=list(report.get('pending',[]))
    seen={(str(row.get('code')),str(row.get('cue_id')),str(row.get('message')))
          for row in pending if isinstance(row,dict)}
    for error in report.get('errors',[]):
        row=error if isinstance(error,dict) else {'code':'emotion_sfx_error','message':str(error)}
        key=(str(row.get('code')),str(row.get('cue_id')),str(row.get('message')))
        if key not in seen:
            pending.append(row);seen.add(key)
    return {'pending':pending}


def load_emotion_sfx_batch_context(path,plan,episode):
    """Use a bounded batch report only when it names this exact plan revision."""
    if path is None:
        return None
    try:
        context=read_json(path)
        require(context.get('script_title')==plan.get('script_title'),'Batch emotional SFX report belongs to another show')
        require(isinstance(episode,str) and episode.strip(),'Batch emotional SFX report needs an episode')
        report=context.get('emotion_sfx_preflight')
        require(isinstance(report,dict),'Batch emotional SFX preflight is missing')
        require(report.get('plan_bindings',{}).get(episode)==plan_digest(plan),
                'Batch emotional SFX report belongs to a different plan revision')
        pending=emotion_sfx_pending_report(report)['pending']
        require(all(isinstance(row,dict) for row in pending),'Batch emotional SFX findings are unreadable')
        return {'pending':[row for row in pending if row.get('episode') is None or str(row['episode'])==episode],
                'report_path':str(Path(path).resolve()),'episode':episode,'plan_sha256':plan_digest(plan)}
    except (OSError,ValueError,RuntimeError,TypeError,AttributeError) as error:
        return {'pending':[{'code':'emotion_sfx_batch_context_unverified','message':str(error)}],
                'report_path':str(path),'episode':episode}


def check_emotion_sfx_usage(project,timeline,manager,plan,state,checkpoint,batch_report=None):
    """Audit emotional additions, then commit only proved saved native usage.

    Every planned audio item is matched once, including original/music/tail.
    They are not diversity candidates, but this prevents hidden manual sounds
    or a stale plan from replacing an episode's actual usage history.
    """
    if batch_report is not None:
        state['emotion_sfx_batch_context']=batch_report
        replace_pending_report(state,checkpoint,timeline,'emotion_sfx_batch',batch_report)
    audio=plan.get('audio',[])
    if not plan.get('script_title') and isinstance(audio,list) and not any(
            isinstance(row,dict) and row.get('role')=='sfx' for row in audio):
        return
    from emotion_sfx import audit_plan,record_plan
    stage='ledger'
    report={}
    try:
        report=audit_plan(plan)
        state['emotion_sfx_usage']=report
        replace_pending_report(state,checkpoint,timeline,'emotion_sfx_usage',emotion_sfx_pending_report(report))
        replace_warning_report(state,'emotion_sfx_usage',report.get('warnings',[]))
        stage='native_verification'
        require(isinstance(audio,list) and all(isinstance(row,dict) for row in audio),
                'Emotional SFX usage not recorded: audio collection is unreadable')
        require(all(row.get('role') in ('original','music','sfx','tail') for row in audio),
                'Emotional SFX usage not recorded: audio role is unknown')
        track_count=timeline.GetTrackCount('audio')
        require(type(track_count) is int and track_count>=0,'Native audio track count is unreadable')
        actual=[]
        for track in range(1,track_count+1):
            items=timeline.GetItemListInTrack('audio',track)
            require(isinstance(items,(list,tuple)),'Native audio item list is unreadable')
            actual.extend((track,index,item) for index,item in enumerate(items))
        require(len(actual)==len(audio),'Emotional SFX usage not recorded: native audio count differs from plan')
        origin=timeline.GetStartFrame()
        used=set();evidence=[]
        for index,segment in enumerate(audio):
            expected_path=os.path.normcase(os.path.normpath(segment['path'])).casefold()
            expected_duration=segment.get('duration',duration(segment,plan['fps']))
            matches=[]
            for track,item_index,item in actual:
                if track!=segment.get('track',1) or (track,item_index) in used:
                    continue
                clip=item.GetMediaPoolItem()
                path=clip.GetClipProperty('File Path') if clip else ''
                if (os.path.normcase(os.path.normpath(path)).casefold()==expected_path and
                        item.GetStart()==origin+segment['at'] and
                        item.GetEnd()-item.GetStart()==expected_duration and
                        abs(item.GetSourceStartFrame()-segment['in'])<=1 and
                        abs(item.GetSourceEndFrame()-segment['out'])<=1):
                    matches.append((track,item_index,item,path))
            require(len(matches)==1,'Emotional SFX usage not recorded: actual audio range differs or is ambiguous for '+str(segment.get('cue_id',index)))
            track,item_index,item,path=matches[0]
            used.add((track,item_index))
            require(timeline.GetIsTrackEnabled('audio',track) is True and item.GetClipEnabled() is True,
                    'Emotional SFX usage not recorded: planned audio track or clip is disabled')
            if segment.get('role')=='sfx':
                evidence.append({'audio_index':index,'cue_id':segment.get('cue_id'),'path':path,
                    'source_start':item.GetSourceStartFrame(),'source_end':item.GetSourceEndFrame(),
                    'start':item.GetStart(),'end':item.GetEnd()})
        stage='native_save'
        require(manager.SaveProject(),'Cannot save emotional SFX usage checks')
        stage='ledger'
        recorded=record_plan(plan,native_evidence={'saved':True,'verified':True,
            'project':project.GetName(),'project_uid':native_uid(project,'Project'),
            'timeline':timeline.GetName(),'timeline_uid':native_uid(timeline,'Timeline'),
            'timeline_start':origin,'audio_count':len(actual),'verified_audio_count':len(used),'cues':evidence})
        recorded['marker_checks']=report.get('warnings',[])
        state['emotion_sfx_usage']=recorded
        replace_pending_report(state,checkpoint,timeline,'emotion_sfx_usage',emotion_sfx_pending_report(recorded))
        if recorded.get('recorded') is not True and not state.get('emotion_sfx_usage',{}).get('pending'):
            pending_check(state,checkpoint,timeline,'emotion_sfx_usage','not_recorded',
                          'Actual emotional SFX usage has not been committed to its ledger')
    except Exception as error:
        state['emotion_sfx_usage']={'status':'pending','recorded':False,'error':str(error),'audit':report}
        if stage in ('native_verification','native_save'):
            record_build_issue(state,checkpoint,timeline,'emotion_sfx_usage',stage,0,error)
        else:
            pending_check(state,checkpoint,timeline,'emotion_sfx_usage','ledger_pending',str(error))
        from review_policy import quality_delivery
        report_only=quality_delivery(state)=='report_only'
        save_field='project_saved' if report_only else 'marker_saved'
        try:
            state['emotion_sfx_usage'][save_field]=bool(manager.SaveProject())
        except Exception:
            state['emotion_sfx_usage'][save_field]=False
        if not state['emotion_sfx_usage'][save_field]:
            record_build_issue(state,checkpoint,timeline,'emotion_sfx_usage','failure_save' if report_only else 'marker_save',0,
                               'Project could not be saved after emotional SFX usage failure' if report_only else
                               'Emotional SFX usage failure marker could not be saved')
    write_json(checkpoint,state)


def recheck_existing_media(resolve,project,plan,checkpoint,emotion_batch_report=None,planning_report=None):
    """Repair only 480P scale on an exact checkpoint match; never append clips."""
    if plan.get('planning_contract',{}).get('workflow')=='task-v1' and planning_report is None:
        from planning_readiness import inspect_planning_readiness
        planning_report=inspect_planning_readiness(plan,required=True)
        require(planning_report['status']=='ready','Planning evidence changed; reconcile before native rechecks: '+
                '; '.join(row['code'] for row in planning_report['issues'][:8]))
    state=read_json(checkpoint);pm=resolve.GetProjectManager()
    from review_policy import bind_quality_delivery,persist_review_report
    bind_quality_delivery(plan,state)
    timeline=named_timelines(project,plan['timeline'])[0]
    require(project.SetCurrentTimeline(timeline),'Cannot select the timeline for native rechecks')
    try:
        media={}
        for kind in ('video','audio'):
            for track in range(1,timeline.GetTrackCount(kind)+1):
                for item in timeline.GetItemListInTrack(kind,track) or []:
                    clip=item.GetMediaPoolItem()
                    if clip:media[clip.GetClipProperty('File Path')]=clip
        check_native_media_preflight(plan,media,state,checkpoint)
    except Exception as error:
        pending_check(state,checkpoint,timeline,'native_media_preflight','source_ranges_unverified',str(error))
    write_planned_markers(state,checkpoint,timeline,plan)
    project_uid=native_uid(project,'Project');timeline_uid=native_uid(timeline,'Timeline')
    from sound_story import validate_sound_story
    sound_report=validate_sound_story(plan,required=True,normalization_receipt=state.get('audio_normalization'))
    state['sound_story']=sound_report
    replace_pending_report(state,checkpoint,timeline,'sound_story',sound_report)
    if planning_report is not None:
        record_planning_report(state,checkpoint,timeline,planning_report)
    state.setdefault('pending_checks',[])[:]=[row for row in state.get('pending_checks',[])
                                             if row.get('source')!='execution_timing']
    timing=inspect_execution_timing(plan,native_fps=timeline.GetSettings().get('timelineFrameRate'))
    for index,issue in enumerate(timing.get('issues',[])):
        pending_check(state,checkpoint,timeline,'execution_timing',
                      'legacy_timing_unverified' if not plan.get('timing_receipt_path') else str(issue.get('code',index)),
                      issue.get('message','Saved timeline timing evidence requires review'),issue.get('at',0))
    eligible=check_timeline_super_scale(timeline,state,checkpoint,'on_reuse',apply=True)
    check_card_coverage(plan,timeline,state,checkpoint)
    check_subtitle_coverage(plan,timeline,state,checkpoint)
    state.setdefault('pending_checks',[])[:]=[row for row in state.get('pending_checks',[])
                                             if not row.get('source','').startswith('subtitle_native:')]
    try:
        require(pm.SaveProject(),'Cannot save existing timeline media checks')
        check_expected_fusion(project,timeline,plan,state,checkpoint,'after_save')
        check_native_subtitles(timeline,plan,state,checkpoint,'after_save')
        # One shared persistence round verifies subtitles, Super Scale and Fusion.
        require(pm.SaveProject(),'Cannot persist subtitle check markers before reopen')
        state.setdefault('native_subtitle_checks',{})['after_reopen']={'status':'pending','reason':'reopen_not_verified'}
        write_json(checkpoint,state)
        require(pm.CloseProject(project),'Cannot close project for Super Scale verification')
        timeline=None
        project=require(pm.LoadProject(state['project']),'Cannot reopen project for Super Scale verification')
        require(native_uid(project,'Project')==project_uid,'Project UID changed on reopen')
        matches=named_timelines(project,plan['timeline'])
        require(len(matches)==1,'Saved timeline missing or duplicated on reopen')
        require(native_uid(matches[0],'Timeline')==timeline_uid,'Timeline UID changed on reopen')
        timeline=matches[0]
        require(project.SetCurrentTimeline(timeline),'Cannot select saved timeline')
        if state.get('episode_bin'):
            folder=check_episode_bin(project,state['episode_bin']['name'],checkpoint=state)
            state['episode_bin_verification']=check_timeline_bin_membership(timeline,folder)
        check_audio_normalization(resolve,project,timeline,plan,state,checkpoint,'after_reopen')
        check_timeline_super_scale(timeline,state,checkpoint,'after_reopen')
        check_expected_fusion(project,timeline,plan,state,checkpoint,'after_reopen')
        check_native_subtitles(timeline,plan,state,checkpoint,'after_reopen')
        check_music_usage(project,timeline,pm,plan,state,checkpoint)
        check_emotion_sfx_usage(project,timeline,pm,plan,state,checkpoint,emotion_batch_report)
        flush_problem_markers(state,checkpoint,timeline)
        state['status']='incomplete' if state.get('issues') else completed_status(state)
        state['snapshot']=snapshot_for_plan(project,plan,state)
        require(pm.SaveProject(),'Cannot persist existing timeline checks and markers')
        from safe_markers import mark_persistence
        mark_persistence(state,True)
        state['project_saved_after_error']=True
    except Exception as error:
        state.update(status='incomplete',error=str(error))
        state['failure_marker']=mark_timeline_failure(timeline,error,token=plan_digest(plan)[:16],state=state)
        try:
            current=pm.GetCurrentProject()
            state['project_saved_after_error']=bool(current and native_uid(current,'Project')==project_uid and pm.SaveProject())
        except Exception:
            state['project_saved_after_error']=False
        if not state['project_saved_after_error']:
            state['failure_marker']={'status':'pending','reason':'project_save_failed_after_marker'}
        from safe_markers import mark_persistence
        mark_persistence(state,state['project_saved_after_error'])
    persist_review_report(state,checkpoint)
    write_json(checkpoint,state)
    return {'status':'already_built' if state['status']=='built' else state['status'],
            'project':state['project'],'timeline':plan['timeline'],'duration_frames':plan['duration'],
            'checkpoint':str(checkpoint),'issues':len(state.get('issues',[])),
            'pending_checks':state.get('pending_checks',[])}


def verify_pending_normalization_content(timeline,plan,receipt):
    """An unsupported meter/API is QA pending only while actual source/gain identity is intact."""
    from audio_normalization import native_items, plan_digest as normalization_digest, _content_hashes, _path
    try:
        if isinstance(receipt,dict):
            require(not receipt.get('plan_digest') or receipt['plan_digest']==normalization_digest(plan),
                    'Pending normalization plan binding changed')
        actual=native_items(timeline,plan)
        saved=receipt.get('items',[]) if isinstance(receipt,dict) else []
        require(not saved or len(saved)==len(actual),'Pending normalization item coverage changed')
        hashes=_content_hashes(actual) if saved else {}
        for index,(item,current) in enumerate(actual):
            if saved:
                prior=saved[index]
                metadata={key:value for key,value in prior.items()
                          if key not in ('before_gain_db','after_gain_db','source_sha256','gain_db')}
                require({key:value for key,value in current.items() if key!='gain_db'}==metadata,
                        'Pending normalization native item identity/range changed')
                require(hashes.get(_path(current['path']))==prior.get('source_sha256'),
                        'Pending normalization source content changed')
                expected=prior.get('after_gain_db',prior.get('before_gain_db'))
            else:
                row=plan['audio'][current['audio_index']]
                expected=row.get('properties',{}).get('AudioVolume',row.get('gain_db',0))
            require(type(expected) in (int,float) and abs(current['gain_db']-expected)<=0.01,
                    'Pending normalization gain changed outside its native receipt')
            if callable(getattr(item,'GetClipEnabled',None)):
                require(item.GetClipEnabled() is True,'Pending normalization native audio clip is disabled')
            if callable(getattr(timeline,'GetIsTrackEnabled',None)):
                require(timeline.GetIsTrackEnabled('audio',current['track']) is True,
                        'Pending normalization native audio track is disabled')
        return {'status':'pending','native_content_verified':True,'issues':[{'severity':'pending',
            'code':'audio_normalization_unverified','message':'Native audio content is intact; normalization requires human review'}]}
    except Exception as error:
        return {'status':'invalid','issues':[{'severity':'error','code':'audio_normalization_native_changed','message':str(error)}]}


def check_audio_normalization(resolve,project,timeline,plan,state,checkpoint,phase,apply=False):
    if not plan.get('audio_normalization'):
        return
    from audio_normalization import apply_native_normalization, verify_native_normalization
    if apply:
        if state.get('issues'):
            state['audio_normalization']={'status':'pending','reason':'Build operations incomplete; normalization not attempted'}
        else:
            state['audio_normalization']=apply_native_normalization(resolve,project,timeline,plan)
        write_json(checkpoint,state)
    report=verify_native_normalization(project,timeline,plan,state.get('audio_normalization'))
    if report['status']=='pending':
        report=verify_pending_normalization_content(timeline,plan,state.get('audio_normalization'))
    state.setdefault('audio_normalization_checks',{})[phase]=report
    state['audio_normalization_required_incomplete']=report['status'] not in ('verified','pending','not_required')
    if report['status']=='verified' and phase=='after_reopen':
        state['audio_normalization']['after_reopen_verified']=True
        from sound_story import validate_sound_story
        state['sound_story']=validate_sound_story(plan,required=True,normalization_receipt=state['audio_normalization'])
        replace_pending_report(state,checkpoint,timeline,'sound_story',state['sound_story'])
    else:
        for issue in report.get('issues',[]):
            if issue.get('severity')=='error':
                record_build_issue(state,checkpoint,timeline,'audio_normalization',phase,0,issue['message'])
            else:
                pending_check(state,checkpoint,timeline,'audio_normalization',phase,issue['message'])
    write_json(checkpoint,state)


def prepare_bundled_plan_fonts(plan):
    """Activate exact packaged fonts for a packaged subtitle style, once per user.

    A font registration receipt is not a native glyph/render certificate.
    Custom templates retain their explicitly reviewed dependency contract.
    """
    if not plan.get('subtitles') or not plan.get('timeline_template'):
        return {'status':'not_required'}
    profile=plan.get('subtitle_profile') or plan.get('style_contract',{}).get('subtitle_profile')
    if profile not in ('domestic','overseas'):
        return {'status':'custom_style_dependency'}
    from bundled_resources import resolve_defaults,ensure_fonts
    resources=resolve_defaults(profile)
    template=Path(plan['timeline_template'])
    if not template.is_file() or hashlib.sha256(template.read_bytes()).hexdigest()!=resources['template_sha256']:
        return {'status':'custom_style_dependency'}
    contract=plan.get('style_contract',{})
    if contract.get('font_sha256'):
        require(contract['font_sha256'].lower()==resources['font_sha256'],
                'Packaged subtitle template requires its exact bundled font; no silent font substitution')
    receipt=ensure_fonts(profile)
    require(receipt.get('status')=='ready','Bundled subtitle font preparation did not complete')
    return receipt


def build(r,plan,output,allow_split=False,project_registry=None,identity_checkpoint=None,adopt_project_uid=None,
          emotion_sfx_batch_report=None,batch_episode=None):
    refuse_unless(type(plan.get('fps')) in (int,float) and plan['fps']==25,
                  'Build requires a 25 fps target plan; preserve source fps and inspect/reconcile legacy timelines without rebuilding',
                  'target_fps_mismatch')
    from review_policy import quality_delivery,bind_quality_delivery,persist_review_report,not_applicable_marker
    quality_delivery(plan)
    require(plan.get('native_snapshot_scope','full_project') in ('full_project','current_timeline'),
            'Unknown native_snapshot_scope; no native edit performed')
    from source_hash_cache import clear as clear_source_hashes
    clear_source_hashes()
    planning=None
    if plan.get('planning_contract',{}).get('workflow')=='task-v1':
        from planning_readiness import inspect_planning_readiness
        planning=inspect_planning_readiness(plan,required=True)
        require(planning['status']=='ready', 'Planning evidence incomplete; no native edit performed: '+
                '; '.join(row['code'] for row in planning['issues'][:8]))
    validate_plan(plan,allow_missing_media=True)
    font_preparation=prepare_bundled_plan_fonts(plan)
    from sound_story import validate_sound_story
    sound_report=validate_sound_story(plan,required=True)
    emotion_batch_report=load_emotion_sfx_batch_context(emotion_sfx_batch_report,plan,batch_episode)
    registry_path=Path(project_registry) if project_registry else default_project_registry()
    registry=load_project_registry(registry_path)
    validate_naming_contract(plan,registry,allow_split,batch_episode)
    project_name=effective_project(plan,registry,allow_split)
    checkpoint=Path(output)
    pm=r.GetProjectManager();safe_current(pm,registry,project_name)
    library=project_library_identity(pm)
    if plan.get('script_title') and not allow_split:require_script_library_identity(library)
    if plan.get('script_title') and not allow_split:
        binding=script_binding(registry,plan['script_title'])
        if binding:
            for key in ('database','folder'):
                if key in binding:
                    refuse_unless(binding[key]==library.get(key),
                            'Registered script project belongs to another Resolve library/folder')
    projects=pm.GetProjectListInCurrentFolder() or []
    if plan.get('script_title') and not allow_split and script_binding(registry,plan['script_title']):
        refuse_unless(project_name in projects,
                'Registered script project is missing from this Resolve folder; reconcile without creating a replacement')
    new_project=project_name not in projects
    previous=read_json(checkpoint) if checkpoint.is_file() else None
    if previous:
        bind_quality_delivery(plan,previous)
        refuse_unless(previous.get('project')==project_name and matching_edit_plan(previous,plan),
                      'Checkpoint belongs to another project or edit plan')
    placeholder=None
    identity_evidence=None
    if new_project:
        refuse_unless(not previous or previous.get('status') not in ('built','built_with_pending'),
                'Completed checkpoint exists but its project is missing; reconcile before retry')
        refuse_unless(not previous or not previous.get('project_uid'),
                      'The checkpoint-owned project is missing; confirm its identity before replacing it',
                      'project_identity_changed')
        timing_report=check_timing_before_edit(plan)
        p=require(pm.CreateProject(project_name),'Could not create project')
        require(p.GetName()==project_name,'Native project name differs from requested script title')
        identity_evidence={'method':'created_by_this_build'}
    else:
        current=pm.GetCurrentProject()
        p=current if current and current.GetName()==project_name else require(pm.LoadProject(project_name),'Could not load script project')
        if previous and previous.get('project_uid'):
            refuse_unless(previous['project_uid']==native_uid(p,'Project'),
                          'Checkpoint project UID changed; no edit performed','project_identity_changed')
        identity_registry=registry if not allow_split else {'titles':{}}
        identity_evidence=project_identity_evidence(p,plan,identity_registry,checkpoint,identity_checkpoint,adopt_project_uid)
        refuse_unless(is_output_fps25(p.GetSetting('timelineFrameRate')),
                      'Existing project must already be 25 fps; no automatic retiming or build reuse',
                      'target_fps_mismatch')
        binding=script_binding(identity_registry,plan.get('script_title',''))
        check_episode_bin(p,plan.get('bin',plan['timeline']),binding,previous)
        for existing_timeline in named_timelines(p,plan['timeline']):
            refuse_unless(is_output_fps25(timeline_frame_rate(existing_timeline)),
                          'Existing timeline must already be 25 fps; preserve it for read-only reconciliation',
                          'target_fps_mismatch')
        placeholder=owned_marker_timeline(p,plan,identity_registry)
        reused=None if placeholder else checked_existing_timeline(p,plan,checkpoint,project_name,r)
        if reused:
            bind_script_project(plan,project_name,registry,registry_path,library,allow_split,p,identity_evidence)
            return recheck_existing_media(r,p,plan,checkpoint,emotion_batch_report,planning)
        timing_report=check_timing_before_edit(plan)
    bind_script_project(plan,project_name,registry,registry_path,library,allow_split,p,identity_evidence)
    if previous:
        refuse_unless(previous.get('status') not in ('built','built_with_pending'),
                'Completed checkpoint has no matching native timeline; reconcile before retry')
    state={'status':'building','project':project_name,'script_title':plan.get('script_title'),
           'project_uid':native_uid(p,'Project'),'snapshot_schema_version':2,
           'execution_plan_sha256':execution_plan_digest(plan),
           'timeline':plan['timeline'],'plan_sha256':plan_digest(plan),'completed':[],
           'execution_timing':timing_report,'native_snapshot_scope':plan.get('native_snapshot_scope','full_project')}
    policy_state={}
    bind_quality_delivery(plan,policy_state)
    state.update(policy_state)
    state['sound_story']=sound_report
    state['bundled_font_preparation']=font_preparation
    if 'style_contract' in plan:
        from style_contract import validate_style_contract
        state['style_contract']=validate_style_contract(plan)
    write_json(checkpoint,state)
    replace_pending_report(state,checkpoint,None,'sound_story',sound_report)
    if planning is not None:
        record_planning_report(state,checkpoint,None,planning)
    check_subtitle_coverage(plan,None,state,checkpoint)
    t=None
    try:
        check_project_format(p,plan,new_project)
        require(is_output_fps25(p.GetSetting('timelineFrameRate')),'Native project frame rate must read back as 25 fps')
        # Existing project format is known here; creation settings were checked
        # above. Recompile against the native project timebase before importing.
        state['execution_timing']=check_timing_before_edit(plan,p.GetSetting('timelineFrameRate'))
        mp=p.GetMediaPool();paths=list(dict.fromkeys(s['path'] for k in ('video','audio') for s in plan.get(k,[])))
        bin_name=plan.get('bin',plan['timeline'])
        binding=script_binding(registry,plan.get('script_title',''))
        episode_folder=select_episode_bin(p,bin_name,binding,previous)
        state['episode_bin']={'name':episode_folder.GetName(),
                              'uid':episode_folder.GetUniqueId()}
        if binding is not None:
            binding.setdefault('episode_bins',{})[bin_name]=dict(state['episode_bin'])
            write_json(registry_path,registry)
        write_json(checkpoint,state)
        media={}
        existing={}
        for clip in episode_folder.GetClipList() or []:
            native_path=clip.GetClipProperty('File Path')
            if native_path:
                key=os.path.normcase(os.path.normpath(native_path)).casefold()
                existing.setdefault(key,[]).append(clip)
        for path in paths:
            try:
                key=os.path.normcase(os.path.normpath(path)).casefold()
                candidates=existing.get(key,[])
                if candidates:
                    require(len(candidates)==1,'Ambiguous existing media path in script project: '+path)
                    media[path]=candidates[0]
                else:
                    imported=require(mp.ImportMedia([path]),'Import failed: '+path)
                    require(len(imported)==1,'Expected exactly one imported item: '+path);media[path]=imported[0]
                member_ids={clip.GetUniqueId() for clip in episode_folder.GetClipList() or []}
                require(media[path].GetUniqueId() in member_ids,
                        'Imported media is not in the episode media bin: '+path)
                if Path(path).suffix.lower() not in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff'):
                    try: properties=media[path].GetClipProperty()
                    except TypeError: properties=None
                    raw=properties.get('FPS') if isinstance(properties,dict) else media[path].GetClipProperty('FPS')
                    try: native_source_fps=float(raw)
                    except (TypeError,ValueError): native_source_fps=None
                    source_report={'path':path,'native_fps':native_source_fps,'raw':raw}
                    if native_source_fps is not None and math.isfinite(native_source_fps) and native_source_fps>0:
                        segments=[s for kind in ('video','audio') for s in plan.get(kind,[]) if s['path']==path]
                        matched=all(abs(native_source_fps-s['source_fps'])<0.001 for s in segments)
                        source_report['status']='verified' if matched else 'mismatch'
                        state.setdefault('native_source_fps',[]).append(source_report)
                        if not matched:
                            media.pop(path,None)
                            raise RuntimeError('Source FPS differs from the native imported source: '+path)
                    else:
                        source_report['status']='unverified_native_fps_not_exposed'
                        state.setdefault('native_source_fps',[]).append(source_report)
                        # The separately compiled source fact remains usable;
                        # missing native metadata must not invent a replacement FPS.
                if any(segment['path']==path for segment in plan['video']):
                    from super_scale import apply_default_480p_super_scale
                    scale_report=apply_default_480p_super_scale(media[path])
                    state.setdefault('super_scale',[]).append({'path':path,'report':scale_report})
                write_json(checkpoint,state)
            except Exception as media_error:
                record_build_issue(state,checkpoint,None,'media',path,0,media_error)
        check_native_media_preflight(plan,media,state,checkpoint)
        source_bounds={(row['kind'],row['index']):row for row in state['native_media_preflight']['sources']}
        placeholder_markers={}
        if placeholder:
            recovered_placeholder=owned_marker_timeline(p,plan,registry)
            require(recovered_placeholder and native_uid(recovered_placeholder,'Timeline')==native_uid(placeholder,'Timeline'),
                    'Marker placeholder changed before construction')
            placeholder_markers=placeholder.GetMarkers() or {}
            state['placeholder_recovery']={'uid':native_uid(placeholder,'Timeline'),
                                           'markers':placeholder_markers}
            write_json(checkpoint,state)
        if plan.get('timeline_template'):
            if placeholder:
                require(mp.DeleteTimelines([placeholder]),'Cannot replace owned empty marker timeline with the required template')
            t=require(mp.ImportTimelineFromFile(plan['timeline_template']),'Cannot import subtitle timeline template')
            require(all(not t.GetItemListInTrack(kind,idx) for kind in ('video','audio','subtitle') for idx in range(1,t.GetTrackCount(kind)+1)),'Template must be empty; do not reuse sample story clips')
            require(t.GetTrackCount('subtitle')>=plan.get('subtitle_track',1),
                    'Template must contain the selected styled subtitle track')
            require(t.SetName(plan['timeline']),'Cannot name imported template timeline')
        else:
            t=placeholder or require(mp.CreateEmptyTimeline(plan['timeline']),'Cannot create timeline')
        require(p.SetCurrentTimeline(t),'Cannot select timeline');require(t.SetStartTimecode('01:00:00:00'),'Cannot set timecode')
        start=t.GetStartFrame();fps=plan['fps']
        state['timeline_uid']=native_uid(t,'Timeline')
        require(is_output_fps25(timeline_frame_rate(t)),'Native timeline frame rate must read back as 25 fps')
        state['execution_timing']=check_timing_before_edit(plan,t.GetSettings().get('timelineFrameRate'))
        if placeholder and t is not placeholder and quality_delivery(state)!='report_only':
            from safe_markers import token_for,write_marker
            for at,marker in placeholder_markers.items():
                receipt=write_marker(t,int(at),marker.get('color','Red'),marker.get('name','自动剪辑异常'),
                                    marker.get('note',''),marker.get('duration',1),marker.get('customData') or
                                    token_for('placeholder',state['execution_plan_sha256']+':'+str(at)))
                state.setdefault('placeholder_marker_mapping',[]).append(receipt)
                require(receipt['status']=='verified',
                        'Cannot retain marker placeholder history in the styled timeline')
        write_json(checkpoint,state)
        # Native SRT append uses timeline end, so insert into an EMPTY subtitle track first.
        if plan.get('subtitles'):
            try:
                srt=checkpoint.parent/(plan['timeline']+'_subtitles.srt')
                srt.write_text('\n\n'.join(f"{n}\n{srt_time(s['start'],fps)} --> {srt_time(s['end'],fps)}\n{s['text']}" for n,s in enumerate(plan['subtitles'],1))+'\n',encoding='utf-8')
                target=plan.get('subtitle_track',1)
                while t.GetTrackCount('subtitle')<target:
                    before=t.GetTrackCount('subtitle')
                    require(t.AddTrack('subtitle'),'Cannot add subtitle track')
                    require(t.GetTrackCount('subtitle')>before,'Native subtitle track was not added')
                sub=require(mp.ImportMedia([str(srt)]),'SRT import failed')[0]
                require(mp.AppendToTimeline([{'mediaPoolItem':sub,'trackIndex':target}]),'SRT append failed')
            except Exception as subtitle_error:
                record_build_issue(state,checkpoint,t,'subtitles',0,0,subtitle_error)
        check_native_subtitles(t,plan,state,checkpoint,'after_import')
        contract=plan.get('style_contract')
        if isinstance(contract,dict):
            tail_index=contract.get('tail_video_index')
        else:
            declared=[index for index,segment in enumerate(plan['video'])
                      if segment.get('is_tail') is True or segment.get('role') in ('tail','tail_frame')]
            tail_index=declared[0] if len(declared)==1 else None
            if len(declared)>1:
                record_build_issue(state,checkpoint,t,'tail_screen','ambiguous',0,
                                   'Multiple explicitly marked tail videos')
        tail_item=None
        state['tail_screen']={'status':'not_declared' if tail_index is None else 'pending',
                              'video_index':tail_index}
        if tail_index is None and plan.get('script_title'):
            record_build_issue(state,checkpoint,t,'tail_screen','missing',0,
                               'Named-script plan must identify its tail video for Screen composite verification')
        if tail_index is not None and Path(plan['video'][tail_index]['path']).suffix.lower()!='.mov':
            record_build_issue(state,checkpoint,t,'tail_screen',tail_index,
                               plan['video'][tail_index].get('at',0),'Tail Screen source must be MOV')
        write_json(checkpoint,state)
        from save_policy import SaveCadence
        interval=plan.get('execution_policy',{}).get('save_interval_segments',1)
        require(type(interval) is int and 1<=interval<=32,'Save interval must be an integer in 1..32')
        cadence=SaveCadence(pm,state,lambda:write_json(checkpoint,state),interval=interval)
        for kind in ('video','audio'):
            ordered=sorted(enumerate(plan.get(kind,[])),key=lambda pair:pair[1].get('track',1))
            for n,s in ordered:
                if s['path'] not in media and any(row.get('kind')=='media' and row.get('index')==s['path']
                                                  for row in state.get('issues',[])):
                    continue
                try:
                    print(json.dumps({'stage':'append','kind':kind,'index':n},ensure_ascii=True),flush=True)
                    # Seed A1 before creating extra audio tracks. Resolve 21.1.0.14
                    # crashed when AddTrack(audio) preceded the first audio item in
                    # a newly constructed timeline; reopened timelines were unaffected.
                    for _ in range(s.get('track',1)):
                        before=t.GetTrackCount(kind)
                        if before>=s.get('track',1):break
                        print(json.dumps({'stage':'add_track','kind':kind,'before':before}),flush=True)
                        require(t.AddTrack(kind,'stereo') if kind=='audio' else t.AddTrack(kind),'Cannot add track')
                        time.sleep(0.1)
                        require(t.GetTrackCount(kind)>before,'AddTrack returned without adding a track; stopped to avoid retry loop')
                    info={'mediaPoolItem':media[s['path']],'startFrame':s['in'],'endFrame':s['out']-1,
                        'recordFrame':start+s['at'],'mediaType':1 if kind=='video' else 2,'trackIndex':s.get('track',1)}
                    expected=s.get('duration',duration(s,fps))
                    measured=source_bounds[(kind,n)].get('native_range_duration')
                    if measured:info['endFrame']=s['out']
                    # Official endpoint is inclusive. Mixed-FPS rounding in 21.1 can
                    # undershoot by one timeline frame; retry only in this new owned
                    # project, at the same source start, with strict readback.
                    boundary_probe=False
                    physical=None
                    for attempt in range(3):
                        items=require(mp.AppendToTimeline([info]),'Timeline append failed')
                        require(items[0], 'Timeline append returned null');i=items[0]
                        require(i.GetStart()==start+s['at'],'Record position mismatch')
                        if measured:
                            try:physical=checked_measured_range(i,s,source_bounds[(kind,n)])
                            except Exception:
                                require(t.DeleteClips(items,False),'Cannot remove an unsafe measured-range append')
                                raise
                        bounds=source_bounds[(kind,n)]
                        edge=(not measured and bounds.get('media_kind')=='video' and s['out']==bounds['out']
                              and s.get('source_fps')!=fps and i.GetEnd()-i.GetStart()==expected)
                        if boundary_probe or edge:
                            try:physical=checked_physical_source_bounds(i,bounds,segment=s,timeline_fps=fps)
                            except Exception:
                                require(t.DeleteClips(items,False),'Cannot remove an unsafe source-boundary probe')
                                raise
                        delta=expected-(i.GetEnd()-i.GetStart())
                        if delta==0:break
                        require(attempt<2 and abs(delta)<=2,'Unexpected frame conversion; no automatic retime')
                        require(t.DeleteClips(items,False),'Cannot remove rounding probe')
                        bounds=source_bounds[(kind,n)]
                        info['endFrame'],boundary_probe=checked_rounding_retry_endpoint(info,s,bounds,delta)
                    require(i.GetEnd()-i.GetStart()==expected,f"Duration mismatch {kind} {n}: expected {expected}, got {i.GetEnd()-i.GetStart()}")
                    if measured:
                        state.setdefault('native_range_duration_readback',[]).append({'kind':kind,'index':n,
                            'api_end_frame':info['endFrame'],'physical_source':physical,
                            'timeline_duration':expected,'speed_percentage':100,'status':'verified'})
                    if boundary_probe or (physical and physical.get('mixed_rate_boundary')):
                        state.setdefault('source_endpoint_compatibility',[]).append({'kind':kind,'index':n,
                            'api_end_frame':info['endFrame'],'physical_source':physical,
                            'timeline_duration':i.GetEnd()-i.GetStart(),'status':'verified'})
                    if Path(s['path']).suffix.lower() not in ('.png','.jpg','.jpeg'):
                        require(abs(i.GetSourceStartFrame()-s['in'])<=1,'Source start readback mismatch')
                    if 'gain_db' in s:
                        require(i.SetProperties({'AudioVolume':s['gain_db']}),'Audio gain failed')
                        require(abs(i.GetProperties().get('AudioVolume',999)-s['gain_db'])<0.01,'Gain readback failed')
                    if s.get('properties'):
                        require(i.SetProperties(s['properties']),'Video properties failed')
                        require(all(i.GetProperties().get(k)==v for k,v in s['properties'].items()),'Video property readback failed')
                    if kind=='video' and n==tail_index:
                        from tail_screen import apply_tail_screen
                        tail_item=i
                        tail_report=apply_tail_screen(r,i)
                        state['tail_screen']={'status':tail_report['status'],'video_index':n,
                                              'after_set':tail_report}
                        write_json(checkpoint,state)
                        require(tail_report['status']=='verified_screen',
                                'Tail Screen composite could not be verified: '+str(tail_report.get('reason')))
                    if s.get('fade_in',0) or s.get('fade_out',0):
                        apply_checked_fades(i,s)
                    if s.get('note'):
                        if quality_delivery(state)=='report_only':
                            state.setdefault('clip_note_markers',[]).append({'kind':kind,'index':n,
                                'label':s.get('label','自动剪辑说明'),'note':s['note'],'marker':not_applicable_marker()})
                        else:
                            from safe_markers import token_for,write_marker
                            receipt=write_marker(i,0,'Blue',s.get('label','自动剪辑说明'),s['note'],1,
                                token_for('clip',state['execution_plan_sha256']+':'+kind+':'+str(n)),span_frames=expected)
                            state.setdefault('clip_note_markers',[]).append({'kind':kind,'index':n,'marker':receipt})
                            if receipt['status']!='verified':
                                pending_check(state,checkpoint,t,'clip_note','write:'+kind+':'+str(n),receipt['reason'],s.get('at',0))
                    if s.get('linear_zoom'):
                        from fusion_zoom import apply_linear_zoom
                        zoom=apply_linear_zoom(i,s['linear_zoom']['start'],s['linear_zoom']['end'],scratch_dir=checkpoint.parent/'fusion',
                                               timeline_fps=timeline_frame_rate(t),expected_source_fps=s.get('source_fps'),
                                               expected_source_range=[s['in'],s['out']])
                        state.setdefault('fusion_zoom',[]).append({'kind':kind,'index':n,'report':zoom})
                    cadence.after_segment({'kind':kind,'index':n,'start':i.GetStart(),'end':i.GetEnd()},
                                          force=(kind=='video' and n==tail_index))
                    if kind=='video' and n==tail_index:
                        from tail_screen import inspect_tail_screen
                        saved_report=inspect_tail_screen(r,i)
                        state['tail_screen']['after_save']=saved_report
                        write_json(checkpoint,state)
                        require(saved_report['status']=='verified_screen',
                                'Tail Screen composite changed after save')
                except Exception as segment_error:
                    if state.get('native_reconciliation_required'):
                        raise
                    record_build_issue(state,checkpoint,t,kind,n,s.get('at',0),segment_error)
        cadence.flush('episode_segments_complete')
        for kind,tracks in plan.get('track_names',{}).items():
            for idx,name in enumerate(tracks,1):
                try: require(t.SetTrackName(kind,idx,name),'Track name failed')
                except Exception as track_error:
                    record_build_issue(state,checkpoint,t,'track_name',str(kind)+':'+str(idx),0,track_error)
        write_planned_markers(state,checkpoint,t,plan)
        if t.GetEndFrame()-start!=plan['duration']:
            record_build_issue(state,checkpoint,t,'duration',0,plan['duration']-1,
                               'Timeline duration differs from the planned duration')
        if tail_index is not None and state['tail_screen'].get('status')!='verified_screen':
            record_build_issue(state,checkpoint,t,'tail_screen',tail_index,plan['video'][tail_index].get('at',0),
                               'Tail Screen composite has not been verified')
        check_audio_normalization(r,p,t,plan,state,checkpoint,'after_apply',apply=True)
        require(pm.SaveProject(),'Save failed')
        check_audio_normalization(r,p,t,plan,state,checkpoint,'after_save')
        eligible=check_timeline_super_scale(t,state,checkpoint,'after_save')
        check_card_coverage(plan,t,state,checkpoint)
        check_expected_fusion(p,t,plan,state,checkpoint,'after_save')
        check_native_subtitles(t,plan,state,checkpoint,'after_save')
        verify_tail=tail_index is not None and state['tail_screen'].get('status')=='verified_screen'
        # Even an HD timeline without Fusion must prove subtitle persistence.
        state.setdefault('native_subtitle_checks',{})['after_reopen']={'status':'pending','reason':'reopen_not_verified'}
        write_json(checkpoint,state)
        require(pm.SaveProject(),'Cannot persist media check markers before reopen')
        require(pm.CloseProject(p),'Cannot close project for saved media verification')
        t=None
        p=require(pm.LoadProject(project_name),'Cannot reopen project for saved media verification')
        require(native_uid(p,'Project')==state['project_uid'],'Project UID changed on reopen')
        matches=named_timelines(p,plan['timeline'])
        require(len(matches)==1,'Saved timeline missing or duplicated on reopen')
        require(native_uid(matches[0],'Timeline')==state['timeline_uid'],'Timeline UID changed on reopen')
        t=matches[0]
        require(p.SetCurrentTimeline(t),'Cannot select saved timeline')
        folder=check_episode_bin(p,state['episode_bin']['name'],checkpoint=state)
        state['episode_bin_verification']=check_timeline_bin_membership(t,folder)
        check_audio_normalization(r,p,t,plan,state,checkpoint,'after_reopen')
        check_timeline_super_scale(t,state,checkpoint,'after_reopen')
        check_expected_fusion(p,t,plan,state,checkpoint,'after_reopen')
        check_native_subtitles(t,plan,state,checkpoint,'after_reopen')
        if verify_tail:
            t,tail_item=reopened_tail_item(p,plan,tail_index)
            from tail_screen import inspect_tail_screen
            reopened_report=inspect_tail_screen(r,tail_item)
            state['tail_screen']['after_reopen']=reopened_report
            if reopened_report['status']=='verified_screen' and state.get('style_contract'):
                state['style_contract']['tail_composite']['runtime_verified']=True
            write_json(checkpoint,state)
            require(reopened_report['status']=='verified_screen',
                    'Tail Screen composite changed after saved project reopen')
        check_music_usage(p,t,pm,plan,state,checkpoint)
        check_emotion_sfx_usage(p,t,pm,plan,state,checkpoint,emotion_batch_report)
        flush_problem_markers(state,checkpoint,t)
        if state.get('issues'):
            raise RuntimeError(str(len(state['issues']))+' edit operations need review; see checkpoint issues')
        require(pm.SaveProject(),'Cannot persist final quality markers')
        from safe_markers import mark_persistence
        mark_persistence(state,True)
        state.update(status=completed_status(state),snapshot=snapshot_for_plan(p,plan,state))
        persist_review_report(state,checkpoint)
        write_json(checkpoint,state)
        if plan.get('script_title') and not allow_split:
            binding=registry['titles'][script_registry_key(registry,plan['script_title'])]
            binding.setdefault('marker_timelines',{}).pop(plan['timeline'],None)
            binding['identity_checkpoint']=str(checkpoint.resolve())
            write_json(registry_path,registry)
        return {'status':state['status'],'project':p.GetName(),'timeline':plan['timeline'],
                'duration_frames':plan['duration'],'checkpoint':str(checkpoint),
                'pending_checks':state.get('pending_checks',[])}
    except Exception as e:
        if state.get('native_reconciliation_required'):
            # Save/receipt outcome is uncertain. Do not append markers or retry
            # native mutations; the task runner requires a fresh native audit.
            state.update(status='incomplete',error=str(e),project_saved_after_error=False)
            persist_review_report(state,checkpoint)
            write_json(checkpoint,state)
            raise
        flush_problem_markers(state,checkpoint,t)
        marker=mark_timeline_failure(t,e,token=plan_digest(plan)[:16],state=state)
        try:
            current=pm.GetCurrentProject()
            saved=bool(current and native_uid(current,'Project')==state['project_uid'] and pm.SaveProject())
        except Exception as save_error:
            saved=False
            state['save_error']=str(save_error)
        if marker.get('status')=='verified' and not saved:
            marker={'status':'pending','reason':'project_save_failed_after_marker','at':marker.get('at')}
        state.update(status='incomplete',error=str(e),failure_marker=marker,project_saved_after_error=saved)
        from safe_markers import mark_persistence
        mark_persistence(state,saved)
        if saved:
            try:state['snapshot']=snapshot_for_plan(current,plan,state)
            except Exception as snapshot_error:state['snapshot_error']=str(snapshot_error)
        persist_review_report(state,checkpoint)
        write_json(checkpoint,state)
        if saved:
            return {'status':'incomplete','project':project_name,'timeline':plan['timeline'],
                    'checkpoint':str(checkpoint),'issues':len(state.get('issues',[])),
                    'failure_marker':marker}
        raise


def render(r,project,timeline,output):
    p=load_project(r,project);ts=[p.GetTimelineByIndex(i) for i in range(1,p.GetTimelineCount()+1)]
    t=require(next((t for t in ts if t.GetName()==timeline),None),'Timeline not found')
    require(is_output_fps25(p.GetSetting('timelineFrameRate')),'Video render requires a 25 fps project; existing edits are not retimed')
    require(is_output_fps25(timeline_frame_rate(t)),'Video render requires a 25 fps timeline; existing edits are not retimed')
    require(p.SetCurrentTimeline(t),'Timeline select failed')
    require(not p.IsRenderingInProgress(),'Resolve already rendering; existing job not interrupted')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=True);name=timeline+'_preview';target=out/(name+'.mp4')
    require(not target.exists(),'Preview exists; choose a new output revision')
    require(p.LoadRenderPreset('H.264 Master'),'H.264 Master preset missing')
    require(p.SetCurrentRenderMode(1),'Render mode failed');require(p.SetCurrentRenderFormatAndCodec('mp4','H264'),'H264 unavailable')
    require(p.SetRenderSettings({'SelectAllFrames':False,'MarkIn':t.GetStartFrame(),'MarkOut':t.GetEndFrame()-1,'TargetDir':str(out),
        'CustomName':name,'ExportVideo':True,'ExportAudio':True,'FormatWidth':int(t.GetSetting('timelineResolutionWidth')),
        'FormatHeight':int(t.GetSetting('timelineResolutionHeight')),'FrameRate':25,
        'ExportSubtitle':True,'SubtitleFormat':'BurnIn','AudioSampleRate':48000}),'Render settings failed')
    job=require(p.AddRenderJob(),'Could not add render job');require(p.StartRendering([job]),'Could not start render')
    deadline=time.time()+1800
    while p.IsRenderingInProgress() and time.time()<deadline:time.sleep(1)
    status=p.GetRenderJobStatus(job)
    result={'schema_version':2,'project':project,'timeline':timeline,'job':job,
            'status':'render_incomplete','render_job_status':status,'path':str(target),'delivery_ready':False}
    write_json(out/'render_result.json',result)
    require(not p.IsRenderingInProgress() and isinstance(status,dict) and status.get('JobStatus')=='Complete' and target.is_file() and target.stat().st_size>0,
            'Preview render incomplete; inspect render_result.json')
    try:
        from render_audio_validation import validate_render_audio
        audio_validation=validate_render_audio(target,cache_dir=out/'audio_validation_cache',require_audio=True)
        if not isinstance(audio_validation,dict):
            audio_validation={'status':'unverified','reason':'Final audio validator returned no readable receipt'}
    except Exception as error:
        audio_validation={'status':'unverified','reason':str(error)}
    result['audio_validation']=audio_validation
    from render_audio_validation import delivery_audio_status, write_audio_qa_marker
    delivery_status=delivery_audio_status(audio_validation)
    result['delivery_ready']=delivery_status!='failed_audio_validation'
    result['status']='render_complete_audio_verified' if delivery_status=='exported' else delivery_status
    if delivery_status=='exported_with_warnings':
        uid=t.GetUniqueId()
        if not isinstance(uid,str) or not uid:
            result['audio_qa_marker']={'status':'pending','reason':'Native timeline UID unavailable'}
            write_json(out/'audio_qa_pending.json',{'timeline':timeline,'audio_validation':audio_validation,
                'code':'final_audio_quality','marker':result['audio_qa_marker']})
        else:
            match=re.search(r'(\d+)',timeline)
            try:
                result['audio_qa_marker']=write_audio_qa_marker(t,r.GetProjectManager(),audio_validation,
                    out/'audio_qa_markers.json',timeline_uid=uid,episode=int(match.group(1)) if match else timeline,
                    variant='preview')
            except Exception as error:
                result['audio_qa_marker']={'status':'pending','reason':str(error),'timeline_uid':uid,
                    'checkpoint':str(out/'audio_qa_markers.json')}
        result['quality_status']=audio_validation.get('status')
    # JobStatus describes Resolve's job, not whether this final summed audio is
    # deliverable. Preserve both facts before raising; never delete the output.
    write_json(out/'render_result.json',result)
    require(result['delivery_ready'],
            'Native preview render completed, but final audio validation '+str(audio_validation.get('status'))+
            '; output retained; inspect render_result.json')
    if delivery_status=='exported':r.GetProjectManager().SaveProject()
    return result


def archive(r,project,output,restore_name):
    p=load_project(r,project);pm=r.GetProjectManager();before=snapshot(p)
    require(not before['missing_media'],'Cannot archive with missing media')
    dest=Path(output).resolve();require(dest.suffix.lower()=='.dra','Archive destination must end with .dra')
    require(not dest.exists(),'Archive exists; choose a new revision')
    restore_name=validated_project_name(restore_name)
    require(restore_name not in pm.GetProjectListInCurrentFolder(),'Restore project must have a new name')
    dest.parent.mkdir(parents=True,exist_ok=True);require(pm.SaveProject(),'Save failed')
    drp=dest.with_suffix('.drp');require(not drp.exists(),'DRP exists; choose a new revision')
    require(pm.ExportProject(project,str(drp),True),'DRP export failed')
    require(pm.ArchiveProject(project,str(dest),True,False,False),'Archive failed')
    require(pm.RestoreProject(str(dest),restore_name),'Archive restore failed')
    restored=require(pm.LoadProject(restore_name),'Restored project load failed');after=snapshot(restored)
    issues=list(after['missing_media'])
    for media in after['media']:
        if media['path'] and media['exists'] and Path(media['path']).suffix.lower() not in ('.srt',):
            try:Path(media['path']).resolve().relative_to(dest)
            except ValueError:issues.append('External restored dependency: '+media['path'])
    def structure(x):
        return [{'name':t['name'],'start':t['start'],'end':t['end'],'tracks':[{'kind':tr['kind'],'index':tr['index'],'enabled':tr['enabled'],
            'items':[{k:i[k] for k in ('name','type','start','end','source_start','source_end','properties','fades','speed')} for i in tr['items']]} for tr in t['tracks']]} for t in x['timelines']]
    if structure(before)!=structure(after):issues.append('Timeline structure changed after restore')
    result={'archive':str(dest),'drp':str(drp),'restored_project':restore_name,'issues':issues,'structure_matches':structure(before)==structure(after),'snapshot':after,
            'status':'restored_structure_verified' if not issues else 'incomplete','render_verification_required':True}
    write_json(dest.parent/(dest.stem+'_restore.json'),result)
    require(not issues,'Restore verification has issues; inspect report')
    return {k:v for k,v in result.items() if k!='snapshot'}


def check_episode_bin(project,name,binding=None,checkpoint=None):
    """Read-only root-folder check before any timeline/media mutation."""
    mp=project.GetMediaPool();root=mp.GetRootFolder()
    folders=[f for f in (root.GetSubFolderList() or []) if f.GetName()==name]
    refuse_unless(len(folders)<=1,'Duplicate episode media-bin names; preserve all folders',
                  'episode_bin_ambiguous')
    receipt=(binding or {}).get('episode_bins',{}).get(name)
    if not receipt and (checkpoint or {}).get('episode_bin',{}).get('name')==name:
        receipt=checkpoint['episode_bin']
    if receipt:
        refuse_unless(bool(folders) and native_uid(folders[0],'Episode bin')==receipt.get('uid'),
                      'Episode media-bin UID changed or folder disappeared; no replacement created',
                      'episode_bin_identity_changed')
    elif folders and binding is not None:
        refuse_unless(False,'Existing episode media bin has no ownership receipt',
                      'episode_bin_unregistered')
    return folders[0] if folders else None


def select_episode_bin(project,name,binding=None,checkpoint=None):
    """Root-folder ownership is native UID based, never a name-only adoption."""
    folder=check_episode_bin(project,name,binding,checkpoint)
    mp=project.GetMediaPool()
    folder=folder or require(mp.AddSubFolder(mp.GetRootFolder(),name),'Cannot create episode media bin')
    require(mp.SetCurrentFolder(folder),'Cannot select episode media bin')
    return folder


def check_timeline_bin_membership(timeline,folder):
    """Verify actual referenced media UIDs, including shared tail/audio files."""
    refuse_unless(folder is not None,'Episode media bin is missing','episode_bin_identity_changed')
    member_ids={native_uid(clip,'Episode media') for clip in (folder.GetClipList() or [])}
    referenced=set()
    for kind in ('video','audio','subtitle'):
        for index in range(1,timeline.GetTrackCount(kind)+1):
            for item in timeline.GetItemListInTrack(kind,index) or []:
                clip=item.GetMediaPoolItem()
                if clip:
                    referenced.add(native_uid(clip,'Timeline media'))
    refuse_unless(referenced<=member_ids,
                  'Actual timeline media is outside its episode root bin; preserve existing placement',
                  'episode_media_bin_mismatch',{'outside_bin_media_uids':sorted(referenced-member_ids)})
    return {'status':'verified','bin':folder.GetName(),'bin_uid':native_uid(folder,'Episode bin'),
            'referenced_media_uids':sorted(referenced)}


def transcribe_files(r,request,output,project,script_title=None,project_registry=None,allow_split=False,
                     identity_checkpoint=None,adopt_project_uid=None):
    """Keep successful file transcripts and continue after ordinary file errors."""
    require(isinstance(request,dict) and isinstance(request.get('files'),list),
            'Transcription request needs files')
    project=validated_project_name(project)
    route={'project':project}
    if script_title:
        route['script_title']=script_title
    registry_path=Path(project_registry) if project_registry else default_project_registry()
    registry=load_project_registry(registry_path)
    if script_title and not allow_split and not script_binding(registry,script_title):
        refuse_unless(project==normalized_script_title(script_title),
                      'New script project must equal script_title exactly','project_name_contract')
    project_name=effective_project(route,registry,allow_split)
    pm=r.GetProjectManager();safe_current(pm,registry,project_name)
    library=project_library_identity(pm)
    if script_title and not allow_split:require_script_library_identity(library)
    binding=script_binding(registry,script_title) if script_title and not allow_split else None
    if binding:
        for key in ('database','folder'):
            if key in binding:
                require(binding[key]==library.get(key),'Registered script project belongs to another Resolve library/folder')
    projects=pm.GetProjectListInCurrentFolder() or []
    if binding:
        require(project_name in projects,'Registered script project is missing; no replacement created')
    if project_name in projects:
        current=pm.GetCurrentProject()
        p=current if current and current.GetName()==project_name else require(pm.LoadProject(project_name),'Could not load transcription project')
        evidence=project_identity_evidence(p,route,registry if not allow_split else {'titles':{}},output,
                                           identity_checkpoint,adopt_project_uid)
        refuse_unless(is_output_fps25(p.GetSetting('timelineFrameRate')),
                      'Existing transcription project must already be 25 fps; no automatic retiming or media import',
                      'target_fps_mismatch')
    else:
        p=require(pm.CreateProject(project_name),'Could not create transcription project')
        require(p.GetName()==project_name,'Native project name differs from requested script title')
        require(p.SetSetting('timelineFrameRate','25'),'Cannot set new transcription project to 25 fps')
        require(is_output_fps25(p.GetSetting('timelineFrameRate')),'New transcription project must read back as 25 fps')
        evidence={'method':'created_by_transcription'}
    bind_script_project(route,project_name,registry,registry_path,library,allow_split,p,evidence)
    binding=script_binding(registry,script_title) if script_title and not allow_split else None
    require(r.OpenPage('edit'),'Cannot enter edit page for native transcription')
    mp=p.GetMediaPool()
    rows=[]
    reconciliation=False
    for row in request['files']:
        path=row.get('path') if isinstance(row,dict) else None
        item={'path':path,'ok':False}
        native_call=False
        try:
            if reconciliation:
                item.update(status='deferred',action='skip',reason='native_reconciliation_required')
                rows.append(item)
                write_json(output,{'project':project_name,'files':rows,'status':'reconcile_required',
                                   'native_reconciliation_required':True})
                continue
            require(isinstance(path,str) and Path(path).is_file(),'Missing transcription media: '+str(path))
            try:number=canonical_episode(row.get('episode',request.get('episode')))
            except RuntimeError as error:
                item.update(status='invalid_input',action='skip',code='episode_unavailable',error=str(error))
                rows.append(item)
                write_json(output,{'project':project_name,'files':rows,'status':'incomplete'})
                continue
            item['episode']=number
            folder=select_episode_bin(p,number,binding)
            if binding is not None:
                binding.setdefault('episode_bins',{})[number]={'name':number,'uid':native_uid(folder,'Episode bin')}
                write_json(registry_path,registry)
            key=os.path.normcase(os.path.normpath(path)).casefold()
            matches=[c for c in (folder.GetClipList() or [])
                     if os.path.normcase(os.path.normpath(c.GetClipProperty('File Path') or '')).casefold()==key]
            require(len(matches)<=1,'Ambiguous existing transcription media: '+path)
            if matches:
                clip=matches[0]
            else:
                native_call=True
                imported=mp.ImportMedia([path])
                native_call=False
                require(imported,'Import failed: '+path)
                require(len(imported)==1,'Expected one transcription media item')
                clip=imported[0]
            require(native_uid(clip,'Transcription media') in
                    {native_uid(member,'Episode media') for member in (folder.GetClipList() or [])},
                    'Transcription media is not in the requested episode root bin')
            if not all(callable(getattr(clip,name,None)) for name in ('TranscribeAudio','GetTranscription')):
                item.update(status='unsupported',action='skip',code='native_transcription_unsupported')
                rows.append(item)
                write_json(output,{'project':project_name,'files':rows,'status':'incomplete'})
                continue
            native_call=True
            item.update(ok=bool(clip.TranscribeAudio()),properties=clip.GetClipProperty(),
                        transcription=clip.GetTranscription())
            native_call=False
            item['status']='transcribed' if item['ok'] else 'failed'
            native_call=True
            saved=pm.SaveProject()
            native_call=False
            require(saved,'Cannot save transcription result')
        except EpisodeConflict as error:
            item.update(ok=False,status='episode_conflict',action='skip',code=error.code,error=str(error))
        except Exception as error:
            reconciliation=native_call
            item.update(ok=False,error=str(error),status='reconcile_required' if reconciliation else 'failed')
        rows.append(item)
        write_json(output,{'project':project_name,'files':rows,
                           'native_reconciliation_required':reconciliation,
                           'status':'reconcile_required' if reconciliation else 'in_progress' if len(rows)<len(request['files']) else
                                    'complete' if all(r['ok'] for r in rows) else 'incomplete'})
    return {'project':project_name,'output':output,'files':len(rows),
            'native_reconciliation_required':reconciliation,
            'all_transcribed':all(item['ok'] for item in rows),
            'failed_files':[item['path'] for item in rows if not item['ok']]}


def mark_failure(r,project,timeline,script_title,project_registry,reason,token,
                 identity_checkpoint=None,adopt_project_uid=None):
    """Mark only a registered script project; never create or alter story clips."""
    require(isinstance(script_title,str) and script_title.strip(),'script_title is required for failure marking')
    registry_path=Path(project_registry or default_project_registry())
    registry=load_project_registry(registry_path)
    binding=script_binding(registry,script_title)
    if not binding:
        return {'status':'pending','reason':'script_project_not_registered'}
    pm=r.GetProjectManager();safe_current(pm,registry,binding['project'])
    library=project_library_identity(pm)
    for key in ('database','folder'):
        if key in binding:
            require(binding[key]==library.get(key),'Registered script project belongs to another library/folder')
    name=binding['project']
    require(name in (pm.GetProjectListInCurrentFolder() or []),
            'Registered script project is missing; no replacement created')
    current=pm.GetCurrentProject()
    p=current if current and current.GetName()==name else require(pm.LoadProject(name),'Cannot load registered script project')
    route={'project':name,'script_title':script_title}
    evidence=project_identity_evidence(p,route,registry,identity_checkpoint=identity_checkpoint,
                                       adopt_project_uid=adopt_project_uid)
    bind_script_project(route,name,registry,registry_path,library,project=p,identity_evidence=evidence)
    project_uid=native_uid(p,'Project')
    matches=named_timelines(p,timeline)
    require(len(matches)<=1,'Duplicate timeline names need manual reconciliation')
    created=not matches
    modern=binding.get('naming_contract')=='script-title-episode-number-v1' or not binding['project'].startswith('AUTOEDIT_')
    if modern:
        refuse_unless(timeline==canonical_episode(timeline),'Marker timeline must use its pure episode number',
                      'episode_name_contract')
        check_episode_bin(p,timeline,binding)
    if created:
        # Legacy marker timelines keep their historical names only inside
        # already registered legacy projects.
        bin_name=canonical_episode(timeline) if modern else timeline
        folder=select_episode_bin(p,bin_name,binding)
        binding.setdefault('episode_bins',{})[bin_name]={'name':bin_name,'uid':native_uid(folder,'Episode bin')}
        write_json(registry_path,registry)
    t=matches[0] if matches else require(p.GetMediaPool().CreateEmptyTimeline(timeline),
                                  'Cannot create marker-only episode timeline')
    require(p.SetCurrentTimeline(t),'Cannot select failure timeline')
    timeline_uid=native_uid(t,'Timeline')
    previous_receipt=binding.get('marker_timelines',{}).get(timeline)
    receipt_owned_before=bool(previous_receipt and previous_receipt.get('project_uid')==project_uid and
                              empty_marker_signature(t)==previous_receipt.get('signature'))
    marker=mark_timeline_failure(t,reason,token=token)
    if marker['status']!='verified':
        return {'status':'pending','project':name,'timeline':timeline,'marker':marker}
    require(pm.SaveProject(),'Failure marker could not be saved')
    require(pm.CloseProject(p),'Cannot close project to verify failure marker')
    p=require(pm.LoadProject(name),'Cannot reopen project to verify failure marker')
    require(native_uid(p,'Project')==project_uid,'Failure project identity changed on reopen')
    matches=named_timelines(p,timeline)
    require(len(matches)==1,'Failure timeline missing on reopen')
    require(native_uid(matches[0],'Timeline')==timeline_uid,'Failure timeline identity changed on reopen')
    markers=matches[0].GetMarkers() or {}
    require(any(isinstance(m,dict) and
                (m.get('customData')==marker['token'] or
                 m.get('name')=='自动剪辑异常 '+token[:8]) for m in markers.values()),
            'Failure marker missing after project reopen')
    if created or receipt_owned_before:
        signature=empty_marker_signature(matches[0])
        if signature is not None:
            binding.setdefault('marker_timelines',{})[timeline]={'project_uid':project_uid,'signature':signature}
            write_json(registry_path,registry)
    return {'status':'verified','project':name,'timeline':timeline,
            'marker':marker,'marker_only_timeline_created':created}


def inspect_identity(r,project):
    """Read only the already open named project; do not switch/save it."""
    pm=r.GetProjectManager();p=pm.GetCurrentProject()
    require(p and p.GetName()==project,
            'Native identity inspection target is not active; no project save or switch performed')
    return {'status':'identity_inspected','project':p.GetName(),'project_uid':native_uid(p,'Project'),
            'library':project_library_identity(pm),
            'timelines':[{'name':p.GetTimelineByIndex(index).GetName(),
                          'uid':native_uid(p.GetTimelineByIndex(index),'Timeline')}
                         for index in range(1,p.GetTimelineCount()+1)]}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='command',required=True)
    q=subs.add_parser('probe');q.add_argument('--output',required=True)
    q=subs.add_parser('transcribe');q.add_argument('--input',required=True);q.add_argument('--output',required=True);q.add_argument('--project',required=True)
    q.add_argument('--script-title');q.add_argument('--project-registry');q.add_argument('--user-requested-split',action='store_true')
    q.add_argument('--identity-checkpoint');q.add_argument('--adopt-project-uid')
    q=subs.add_parser('build');q.add_argument('--plan',required=True);q.add_argument('--output',required=True)
    q.add_argument('--emotion-sfx-batch-report');q.add_argument('--batch-episode')
    q.add_argument('--project-registry');q.add_argument('--user-requested-split',action='store_true')
    q.add_argument('--identity-checkpoint');q.add_argument('--adopt-project-uid')
    q=subs.add_parser('render');q.add_argument('--project',required=True);q.add_argument('--timeline',required=True);q.add_argument('--output',required=True)
    q.add_argument('--user-requested-output',action='store_true')
    q=subs.add_parser('export');q.add_argument('--project',required=True);q.add_argument('--output',required=True)
    q.add_argument('--user-requested-output',action='store_true')
    q=subs.add_parser('archive');q.add_argument('--project',required=True);q.add_argument('--output',required=True);q.add_argument('--restore-name',required=True);q.add_argument('--experimental-native-archive',action='store_true')
    q.add_argument('--user-requested-output',action='store_true');q.add_argument('--user-requested-split',action='store_true')
    q=subs.add_parser('verify');q.add_argument('--project',required=True);q.add_argument('--output',required=True)
    q=subs.add_parser('mark-failure');q.add_argument('--project',required=True);q.add_argument('--timeline',required=True)
    q.add_argument('--script-title',required=True);q.add_argument('--project-registry')
    q.add_argument('--reason',required=True);q.add_argument('--token',required=True)
    q.add_argument('--identity-checkpoint');q.add_argument('--adopt-project-uid')
    q=subs.add_parser('inspect-identity');q.add_argument('--project',required=True)
    args=parser.parse_args(argv)
    if args.command in ('render','export','archive'):
        require(args.user_requested_output,'Explicit --user-requested-output is required before rendering or exporting')
    if args.command=='archive':
        require(args.user_requested_split,
                'Archive restore creates a separate project; explicit --user-requested-split is required')
    if args.command=='build':
        # Fail malformed new sound plans before even connecting to Resolve.
        new_plan=validate_plan(read_json(args.plan),allow_missing_media=True)
        from sound_story import validate_sound_story
        validate_sound_story(new_plan,required=True)
    r=connect();pm=r.GetProjectManager()
    if args.command=='probe':
        p=pm.GetCurrentProject();result={'version':r.GetVersionString(),'project':p.GetName() if p else None,'page':r.GetCurrentPage()};write_json(args.output,result)
    elif args.command=='transcribe':
        result=transcribe_files(r,read_json(args.input),args.output,args.project,args.script_title,
                                 args.project_registry,args.user_requested_split,args.identity_checkpoint,args.adopt_project_uid)
    elif args.command=='build':
        try:
            result=build(r,new_plan,args.output,args.user_requested_split,args.project_registry,
                         args.identity_checkpoint,args.adopt_project_uid,args.emotion_sfx_batch_report,args.batch_episode)
        except EpisodeConflict as error:
            result=error.result()
    elif args.command=='mark-failure':
        try:
            result=mark_failure(r,args.project,args.timeline,args.script_title,args.project_registry,args.reason,args.token,
                                args.identity_checkpoint,args.adopt_project_uid)
        except EpisodeConflict as error:
            result=error.result()
    elif args.command=='inspect-identity':
        result=inspect_identity(r,args.project)
    elif args.command=='render':result=render(r,args.project,args.timeline,args.output)
    elif args.command=='export':
        p=load_project(r,args.project);dest=Path(args.output).resolve()
        require(dest.suffix.lower()=='.drp' and not dest.exists(),'Choose a new .drp output path')
        dest.parent.mkdir(parents=True,exist_ok=True);require(pm.SaveProject(),'Save failed')
        require(pm.ExportProject(args.project,str(dest),True),'DRP export failed')
        require(dest.is_file() and dest.stat().st_size>0,'DRP file absent')
        result={'status':'exported_not_portable_until_relinked','path':str(dest)}
    elif args.command=='archive':
        require(args.experimental_native_archive,'Native ArchiveProject crashed on this Resolve build; default delivery uses export + package_media --preserve-names + portable_project. Explicit experimental opt-in required.')
        result=archive(r,args.project,args.output,args.restore_name)
    elif args.command=='verify':
        result=snapshot(load_project(r,args.project));write_json(args.output,result);require(not result['missing_media'],'Missing referenced media')
        require(not result['fusion_issues'],'Fusion graph or source binding needs reconciliation')
        result={'project':args.project,'missing_media':result['missing_media'],'output':args.output}
    visible=result
    if args.command=='build':
        visible={key:value for key,value in result.items() if key!='pending_checks'}
        visible['pending_check_count']=len(result.get('pending_checks',[]))
        visible['pending_summary']=compact_pending_checks(result.get('pending_checks',[]))
        visible.setdefault('checkpoint',str(Path(args.output).resolve()))
    print(json.dumps(visible,ensure_ascii=True),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'error','error':str(e)},ensure_ascii=True),file=sys.stderr,flush=True);sys.exit(1)
