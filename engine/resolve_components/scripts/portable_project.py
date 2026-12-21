"""Make a checked DRP + full-media package via official RelinkClips/ExportProject.

Fallback for builds where ArchiveProject is unstable. Uses only an exported DRP
and an explicit successful package_media manifest. Requires explicit user requests
for both output and a separate recovery project. Never edits the source project.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from resolve_edit import connect, require, safe_current, snapshot, all_clips, read_json, write_json, validated_project_name


def key(path):
    return str(Path(path).resolve()).casefold()


def signature(snap):
    def fusion_sig(item):
        f=item.get('fusion')
        if not f:return None
        return {'count':f['comp_count'],'names':f['comp_names'],'status':f['status'],'compositions':[
            {k:c.get(k) for k in ('name','duration_frames','comp_range','nodes','connections','endpoint_keys','size_values')}
            for c in f['compositions']]}
    return [{'name':t['name'],'start':t['start'],'end':t['end'],'markers':t['markers'],'tracks':[
        {'kind':tr['kind'],'index':tr['index'],'enabled':tr['enabled'],'items':[
            dict({k:i[k] for k in ('name','type','start','end','source_start','source_end','properties','fades','speed')},fusion=fusion_sig(i))
            for i in tr['items']]} for tr in t['tracks']]} for t in snap['timelines']]


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--drp',required=True);a.add_argument('--manifest',required=True);a.add_argument('--project',required=True)
    a.add_argument('--output',required=True);a.add_argument('--report',required=True)
    a.add_argument('--user-requested-output',action='store_true',help='The user explicitly requested project/media output')
    a.add_argument('--user-requested-split',action='store_true',help='The user explicitly requested a separate recovery project')
    args=a.parse_args(argv)
    # Reject before reading inputs, connecting to Resolve, or creating any outputs.
    require(args.user_requested_output,'Explicit --user-requested-output is required before portable project output')
    require(args.user_requested_split,'Explicit --user-requested-split is required before creating a separate recovery project')
    manifest=read_json(args.manifest);require(manifest.get('success') and manifest.get('files'),'Media package is not complete')
    out=Path(args.output).resolve();require(not out.exists(),'DRP output already exists')
    args.project=validated_project_name(args.project)
    mapping={}
    root=Path(args.manifest).resolve().parent
    for original in manifest['files']:
        row=dict(original)
        target=(root/row['relative_path']).resolve()
        require(target.is_relative_to(root/'media'),'Manifest media path escapes package')
        row['packaged_path']=str(target)
        mapping[key(original['source_path'])]=row
        mapping[key(original['packaged_path'])]=row
    # Revalidate bytes before modifying media references, not just file existence.
    for original in manifest['files']:
        row=mapping[key(original['source_path'])]
        path=Path(row['packaged_path']);require(path.is_file(),'Packaged media missing: '+str(path))
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        require(digest==row['sha256'],'Packaged media checksum mismatch: '+str(path))
    r=connect();pm=r.GetProjectManager();safe_current(pm)
    require(args.project not in pm.GetProjectListInCurrentFolder(),'Project already exists; choose new revision')
    require(pm.ImportProject(str(Path(args.drp).resolve()),args.project),'ImportProject failed')
    p=require(pm.LoadProject(args.project),'Load imported project failed');before=snapshot(p)
    require(not before['fusion_issues'],'Imported Fusion graph/source binding needs reconciliation')
    log={'status':'incomplete','project':args.project,'replaced':[],'output':str(out),'issues':[]}
    write_json(args.report,log)
    try:
        for c in all_clips(p.GetMediaPool().GetRootFolder()):
            source=c.GetClipProperty('File Path')
            if not source:continue
            row=require(mapping.get(key(source)),'Project dependency absent from package: '+source)
            name=c.GetName();target=row['packaged_path']
            print(json.dumps({'replace':name},ensure_ascii=True),flush=True)
            if Path(source).suffix.lower()=='.srt':
                # Appended SRT cues become native subtitle objects with embedded
                # text, not media-backed clips. The unused imported SRT bin item
                # has no ReplaceClip support. Keep the full SRT in the package,
                # remove only that imported bin item, and compare all cue text
                # and positions below. Never remove a referenced media item.
                media_id=c.GetMediaId()
                for idx in range(1,p.GetTimelineCount()+1):
                    tl=p.GetTimelineByIndex(idx)
                    for kind in ('video','audio','subtitle'):
                        for tr in range(1,tl.GetTrackCount(kind)+1):
                            for item in tl.GetItemListInTrack(kind,tr) or []:
                                ref=item.GetMediaPoolItem()
                                require(not ref or ref.GetMediaId()!=media_id,'SRT is directly referenced; cannot remove bin item')
                require(p.GetMediaPool().DeleteClips([c]),'Cannot remove unused imported SRT bin item')
                log['replaced'].append({'source':source,'target':target,'name':name,'native_subtitles':'embedded; unused SRT bin item removed; source SRT retained in package'})
                write_json(args.report,log)
                continue
            require(Path(source).name.casefold()==Path(target).name.casefold(),
                    'Package must preserve original filenames. Use package_media.py --preserve-names; ReplaceClip can shift mixed-FPS source offsets.')
            require(p.GetMediaPool().RelinkClips([c],str(Path(target).parent)),'RelinkClips failed: '+name)
            require(key(c.GetClipProperty('File Path'))==key(target),'Replacement path readback failed: '+name)
            if c.GetName()!=name:require(c.SetName(name),'Could not preserve display name')
            log['replaced'].append({'source':source,'target':target,'name':name});write_json(args.report,log)
        require(pm.SaveProject(),'Save relinked project failed')
        after=snapshot(p);require(not after['missing_media'],'Relinked media missing')
        require(not after['fusion_issues'],'Relink left a stale or invalid Fusion source binding')
        require(all(not m['path'] or Path(m['path']).resolve().is_relative_to(root/'media') for m in after['media']),
                'Restored project still has an external media dependency')
        require(signature(before)==signature(after),'Media replacement changed timeline structure')
        out.parent.mkdir(parents=True,exist_ok=True)
        require(pm.ExportProject(args.project,str(out),True),'Portable DRP export failed')
        require(out.is_file() and out.stat().st_size>0,'Exported DRP absent')
        log.update(status='references_relocated',structure_matches=True,snapshot=after,independent_import_render_required=True)
        write_json(args.report,log)
        print(json.dumps({k:v for k,v in log.items() if k not in ('snapshot','replaced')},ensure_ascii=True),flush=True)
    except Exception as e:
        log['issues'].append(str(e));write_json(args.report,log);raise


if __name__=='__main__':
    try:main()
    except Exception as e:print(json.dumps({'status':'error','error':str(e)},ensure_ascii=True),flush=True);sys.exit(1)
