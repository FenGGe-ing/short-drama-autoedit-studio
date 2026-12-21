"""Bounded, ownership-checked Resolve timeline markers; facts stay in checkpoints."""
from __future__ import annotations
import hashlib
import math
import re


def token_for(namespace, key):
    return 'autoedit:'+namespace+':'+hashlib.sha256(str(key).encode('utf-8')).hexdigest()[:24]


def frame_number(value, default=0):
    return int(value) if type(value) in (int,float) and math.isfinite(value) else default


def marker_payload(marker):
    return {key:marker.get(key) for key in ('color','name','note','duration','customData')}


def read_markers(timeline):
    value=timeline.GetMarkers()
    if not isinstance(value,dict):
        raise RuntimeError('Native marker inventory is unreadable')
    return {int(float(frame)):marker for frame,marker in value.items()}


def write_marker(timeline, at, color, name, note, duration, custom, previous=None,span_frames=None):
    """Never identify by display name, replace an unrelated marker or drop a collision."""
    original=frame_number(at)
    receipt={'status':'pending','original_at':original,'token':custom,
             'payload':{'color':color,'name':str(name),'note':str(note),
                        'duration':duration,'customData':custom}}
    if timeline is None:
        return dict(receipt,reason='timeline_unavailable')
    try:
        endpoint=max(0,int(timeline.GetEndFrame()-timeline.GetStartFrame() if span_frames is None else span_frames)-1)
        position=max(0,min(original,endpoint))
        markers=read_markers(timeline)
        owned=[(frame,m) for frame,m in markers.items()
               if isinstance(m,dict) and m.get('customData')==custom]
        if len(owned)>1:
            return dict(receipt,reason='duplicate_owned_marker_requires_review')
        if owned:
            frame,marker=owned[0]
            receipt['payload']['duration']=max(1,min(frame_number(duration,1),endpoint-frame+1))
            if marker_payload(marker)==receipt['payload']:
                return dict(receipt,status='verified',at=frame,deduplicated=True)
            # An exact prior receipt proves the plugin's old content. A manual
            # change to that content is preserved, even with our customData.
            if not previous or marker_payload(marker)!=previous.get('payload'):
                return dict(receipt,at=frame,reason='owned_marker_changed_requires_review')
            if not timeline.DeleteMarkerAtFrame(frame):
                return dict(receipt,at=frame,reason='native_marker_delete_failed')
            markers=read_markers(timeline)
            if frame in markers:
                return dict(receipt,at=frame,reason='native_marker_delete_readback_failed')
            position=frame
        # All frames are considered, with nearest free frame first. This works
        # with absolute start timecodes because marker frames are relative.
        free=(candidate for offset in range(endpoint+1)
              for candidate in ((position,) if offset==0 else (position-offset,position+offset))
              if 0<=candidate<=endpoint and candidate not in markers)
        candidate=next(free,None)
        if candidate is None:
            return dict(receipt,reason='no_free_marker_frame',at=position)
        bounded_duration=max(1,min(frame_number(duration,1),endpoint-candidate+1))
        receipt['payload']['duration']=bounded_duration
        if not timeline.AddMarker(candidate,color,str(name),str(note),bounded_duration,custom):
            return dict(receipt,reason='native_marker_refused',at=candidate)
        actual=read_markers(timeline).get(candidate)
        if not isinstance(actual,dict) or marker_payload(actual)!=receipt['payload']:
            return dict(receipt,reason='native_marker_readback_failed',at=candidate)
        return dict(receipt,status='verified',at=candidate)
    except Exception as error:
        return dict(receipt,reason=str(error))


def diagnostic_class(code):
    # Evidence-list ordinals are not distinct diagnostic classes.
    return re.sub(r':\d+(?=:|$)','',str(code))


def group_findings(state, limit=8):
    groups={}
    for field in ('pending_checks','issues','warning_checks'):
        for index,row in enumerate(state.get(field,[])):
            source=str(row.get('source',row.get('kind','issue')))
            code=diagnostic_class(row.get('code',row.get('kind','issue')))
            key=source+':'+code
            group=groups.setdefault(key,{'key':key,'source':source,'code':code,'members':[]})
            group['members'].append({'field':field,'index':index,
                                     'original_at':frame_number(row.get('at',0))})
    values=[groups[key] for key in sorted(groups)]
    if len(values)>limit:
        extra=values[limit:]
        values=values[:limit]+[{'key':'overflow','source':'additional_checks','code':'overflow',
            'members':[dict(member,group=group['key']) for group in extra for member in group['members']]}]
    return values


def flush_markers(state, timeline, checkpoint):
    """Map every fact to at most nine visible representatives, retaining full facts."""
    from review_policy import quality_delivery, REPORT_ONLY, not_applicable_marker
    if quality_delivery(state) == REPORT_ONLY:
        for field in ('pending_checks', 'issues', 'warning_checks'):
            for row in state.get(field, []):
                row['marker'] = not_applicable_marker()
        state['marker_flush'] = {'status': 'not_applicable', 'reason': REPORT_ONLY,
                                 'representatives': 0,
                                 'facts': sum(len(state.get(field, [])) for field in ('pending_checks', 'issues', 'warning_checks'))}
        return state['marker_flush']
    stable=state.get('execution_plan_sha256',state['plan_sha256'])
    previous=state.get('marker_groups',[])
    previous_by_token={row.get('marker',{}).get('token'):row.get('marker',{}) for row in previous}
    # Checkpoint receipts are the only authority to retire old word markers.
    retire={}
    for field in ('pending_checks','issues','warning_checks'):
        for row in state.get(field,[]):
            old=row.get('marker',{})
            custom=old.get('token')
            if custom and custom.startswith('autoedit:error:'):
                retire[custom]=old
    retire.update(state.get('marker_retirement_queue',{}))
    state['marker_retirement_queue']=retire
    retirement_errors=[]
    if timeline is not None and retire:
        try:
            markers=read_markers(timeline)
            for frame,marker in markers.items():
                custom=marker.get('customData') if isinstance(marker,dict) else None
                if custom not in retire:
                    continue
                receipt=retire[custom]
                # Legacy receipts omitted full payload; token alone proves
                # ownership but also require its known plugin-generated name.
                if receipt.get('payload') and marker_payload(marker)!=receipt['payload']:
                    retirement_errors.append({'token':custom,'reason':'owned_marker_changed_requires_review'})
                    continue
                if not receipt.get('payload') and marker.get('name')!='自动剪辑异常 '+custom.rsplit(':',1)[-1][:8]:
                    retirement_errors.append({'token':custom,'reason':'legacy_marker_name_changed_requires_review'})
                    continue
                if not timeline.DeleteMarkerAtFrame(frame) or frame in read_markers(timeline):
                    retirement_errors.append({'token':custom,'reason':'legacy_marker_retirement_failed'})
            remaining=read_markers(timeline)
            active={m.get('customData') for m in remaining.values() if isinstance(m,dict)}
            state['marker_retirement_queue']={token:receipt for token,receipt in retire.items() if token in active}
        except Exception as error:
            retirement_errors.append({'reason':str(error)})
    groups=group_findings(state)
    desired_tokens={token_for('checks',stable+':'+g['key']) for g in groups}
    summary_retire=dict(state.get('marker_summary_retirement_queue',{}))
    summary_retire.update({custom:old for custom,old in previous_by_token.items()
                           if custom and custom not in desired_tokens})
    state['marker_summary_retirement_queue']=summary_retire
    # Retire obsolete summaries only if the entire native payload still equals
    # its saved receipt. Human-edited markers are always kept.
    if timeline is not None:
        try:
            markers=read_markers(timeline)
            for frame,marker in markers.items():
                custom=marker.get('customData') if isinstance(marker,dict) else None
                old=summary_retire.get(custom)
                if old and custom not in desired_tokens:
                    if marker_payload(marker)!=old.get('payload'):
                        retirement_errors.append({'token':custom,'reason':'owned_marker_changed_requires_review'})
                    elif not timeline.DeleteMarkerAtFrame(frame) or frame in read_markers(timeline):
                        retirement_errors.append({'token':custom,'reason':'obsolete_summary_retirement_failed'})
            active={m.get('customData') for m in read_markers(timeline).values() if isinstance(m,dict)}
            state['marker_summary_retirement_queue']={token:receipt for token,receipt in summary_retire.items()
                                                       if token in active and token not in desired_tokens}
        except Exception as error:
            retirement_errors.append({'reason':str(error)})
    results=[]
    for group in groups:
        custom=token_for('checks',stable+':'+group['key'])
        count=len(group['members'])
        first=group['members'][0]
        first_fact=state[first['field']][first['index']]
        note=(f'{count} review findings; full facts: {checkpoint}\n'
              f'{group["source"]} / {group["code"]}\n'+
              str(first_fact.get('message',first_fact.get('error','')))[:300])
        receipt=write_marker(timeline,first['original_at'],'Red',
            '自动剪辑待核 '+group['code'][:36],note,1,custom,previous_by_token.get(custom))
        group['marker']=receipt;group['count']=count
        for member in group['members']:
            row=state[member['field']][member['index']]
            row['marker']=dict({key:value for key,value in receipt.items() if key!='payload'},
                               original_at=member['original_at'],aggregated=True,group_key=group['key'])
        results.append(group)
    state['marker_groups']=results
    state['marker_flush']={'status':'verified' if not retirement_errors and
        not state.get('marker_retirement_queue') and not state.get('marker_summary_retirement_queue') and
        all(g['marker']['status']=='verified' for g in results) else 'pending',
        'representatives':len(results),'facts':sum(g['count'] for g in results),
        'retirement_errors':retirement_errors,'saved':False}
    return state['marker_flush']


def mark_persistence(state, saved):
    from review_policy import quality_delivery, REPORT_ONLY
    if quality_delivery(state) == REPORT_ONLY:
        state['project_save'] = {'status': 'verified' if saved else 'failed', 'saved': bool(saved),
                                 'project_uid': state.get('project_uid'), 'timeline_uid': state.get('timeline_uid')}
        return
    state.setdefault('marker_flush',{})['saved']=bool(saved)
    for field in ('pending_checks','issues','warning_checks','planned_markers','clip_note_markers'):
        for row in state.get(field,[]):
            receipt=row.get('marker',{})
            receipt['saved']=bool(saved)
            if not saved and receipt.get('status')=='verified':
                receipt.update(status='pending',reason='project_save_failed_after_marker')
    for group in state.get('marker_groups',[]):
        group.get('marker',{})['saved']=bool(saved)
    if not saved:
        state.setdefault('marker_flush',{})['status']='pending'
