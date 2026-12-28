"""Single-episode offline planner. Public entry point: plan(job, work)."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

from local_evidence import clean, file_state, gather, local_env, save, speech, visual
from pipeline_metrics import stage


_NUMERALS = str.maketrans('零一二三四五六七八九两〇', '012345678920')


def number(text):
    # Episodes may be written digit by digit (一二、〇七) or with units (十二).
    text = str(text).translate(_NUMERALS)
    if text.isdecimal():
        return int(text)
    n, digit = 0, 0
    for c in text:
        if c.isdecimal(): digit=digit*10+int(c)
        else:
            n+=(digit or 1)*{"十":10,"百":100,"千":1000}[c]
            digit=0
    return n+digit


def script_lines(path):
    if path.suffix.lower()==".docx":
        ns="{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with ZipFile(path) as doc:
            body=ElementTree.fromstring(doc.read("word/document.xml"))
        lines=[]
        for p in body.iter(ns+"p"):
            text="".join(t.text or "" if t.tag==ns+"t" else "\n" for t in p.iter() if t.tag in {ns+"t",ns+"br"})
            lines.extend(text.splitlines())
    elif path.suffix.lower()==".txt":
        lines=path.read_text(encoding="utf-8-sig").splitlines()
    else:
        raise ValueError("自动剪辑支持 UTF-8 TXT 或 DOCX 剧本")
    return [s.strip() for s in lines if s.strip()]


def episode_headings(lines):
    header=re.compile(r"^(?:第\s*([零〇一二两三四五六七八九十百千\d]+)\s*[集话]|(?:EP(?:ISODE)?\s*)(\d+))(?=\s|$|[：:（(、.\-])",re.I)
    indices=[]
    for i,s in enumerate(lines):
        m=header.match(s)
        if m: indices.append((i,number(m.group(1) or m.group(2))))
    return indices


@lru_cache(maxsize=2)
def _script_index(path, state):
    """Share one immutable parse across a batch, never mutable dialogue rows."""
    lines = tuple(script_lines(path))
    if file_state(path) != state:
        raise ValueError("读取期间剧本已变动，请确认剧本版本后再试。")
    return lines, tuple(episode_headings(lines))


def get_dialogue(path, episode, require_heading=False, *, neighbors=None, scope=None):
    path=Path(path).resolve()
    lines,indices=_script_index(path,file_state(path))
    if require_heading and not indices:
        raise ValueError("多集任务需要按集标注的剧本，请使用“第73集”或“EP73”等分集标题。")
    if indices:
        matches=[i for i,n in indices if n==int(episode)]
        if len(matches)!=1: raise ValueError(f"无法唯一定位剧本第{episode}集")
        start=matches[0]
        end=next((i for i,n in indices if i>start),len(lines))
        # Read the neighboring dialogue from this same script snapshot. Keep
        # it out of picture selection, speech alignment and subtitle planning.
        if neighbors is not None:
            position=indices.index((start,int(episode)))
            for direction in (-1,1):
                for step in (1,2):
                    index=position+direction*step
                    expected=int(episode)+direction*step
                    if not 0<=index<len(indices) or (scope is not None and str(expected) not in scope):
                        break
                    first,number=indices[index]
                    if number!=expected or sum(n==number for _,n in indices)!=1:
                        break
                    stop=indices[index+1][0] if index+1<len(indices) else len(lines)
                    try:
                        neighbors[number]=dialogue_from_lines(lines[first+1:stop])
                    except ValueError:
                        break
        lines=lines[start+1:end]
    return list(lines), dialogue_from_lines(lines)


def dialogue_from_lines(lines):
    skip=re.compile(r"^(?:场景|时[间段]|地点|人物|角色|环境|音效|音乐|镜头|画面|动作|出场人物|本集|注[意释]?|转场|道具|字幕|字卡|场次|服装)\s*$")
    dialogue=[]
    scene=''
    actions=[]
    transition=''
    in_flashback=False

    def close_scene():
        if dialogue and actions and dialogue[-1]['scene']==scene:
            dialogue[-1]['action_after']=' '.join(actions)

    for s in lines:
        if re.match(r'^[【\[]\s*(?:闪回结束|闪回|闪出|回到现实|回到现在)[^】\]]*[】\]]',s):
            close_scene()
            transition=s
            in_flashback='闪回' in s and '结束' not in s
            actions=[]
            continue
        if re.fullmatch(r'\d+\s*[-－]\s*\d+.*',s) or s.startswith(('场景：','场景:')):
            close_scene()
            scene=s.strip()
            actions=[]
            continue
        if s[0] in '△▲' or s.startswith(('动作：','动作:','画面：','画面:')):
            actions.append(s.lstrip('△▲').strip())
            continue
        match=re.match(r"^([^：:]{1,45})\s*[：:]\s*(.+)$",s)
        if not match: continue
        speaker,text=match.groups()
        if s[0] in "△▲【#*" or skip.match(speaker.strip()) or re.search(r"场景|\d\s*[-－]\s*\d",speaker): continue
        if len(re.split(r"[（(]",speaker)[0].strip())>16: continue
        text=re.sub(r"[（(][^）)]*[）)]","",text).strip()
        if clean(text):
            dialogue.append(dict(speaker=speaker,text=text,scene=scene,action_before=' '.join(actions),
                                 transition_before=transition,flashback=in_flashback))
            actions=[]
            transition=''
    close_scene()
    if not dialogue: raise ValueError("未读到本集角色对白，请使用“角色：台词”格式的单集或分集剧本")
    return dialogue


def _verify_inputs(rows, script, script_state, *, extra=(), selected=()):
    if file_state(script) != script_state:
        raise ValueError("剪辑期间剧本已变动，请确认剧本版本后再试。")
    sources = {Path(row['path']):row for row in rows}
    chosen = {Path(item['path']) for item in selected if item.get('path')}
    for row in extra or ():
        if Path(row['path']) in chosen:
            sources.setdefault(Path(row['path']), row)
    versions = []
    for path, row in sources.items():
        if file_state(row['path']) != tuple(row['source_state']):
            raise ValueError(f"原素材在读取后发生更改，请重新提交本次任务。{Path(row['path']).name}")
        if path in chosen:
            versions.append(dict(path=str(path), state=list(row['source_state']), sha256=row['hash']))
    return versions


def plan(job: dict, work: Path, *, source_rows=None) -> dict:
    work=Path(work).resolve()
    work.mkdir(parents=True,exist_ok=True)
    root=Path(job["model_root"]).resolve()
    os.environ.update(local_env(root))
    report=dict(warnings=[],episode=str(job["episode"]),status="analysing")
    report_path=work/"planner_report.json"
    try:
        from model_policy import configure_job
        from model_api import is_api
        job=configure_job(dict(job))
        if is_api(job.get('model_profile')):
            import api_episode
            from model_transport import validate_cached_access
            validate_cached_access(work,job['model_profile'])
            job=api_episode.begin(job,work,report)
        with stage(report,'读取分集剧本和原素材'):
            episode=str(job["episode"])
            # Neither a local job nor an API job may silently include unselected episodes.
            selected=job.get('_script_scope',(episode,))
            scope=tuple(map(str,selected if isinstance(selected,(tuple,list,set,frozenset)) else (selected,)))
            job=dict(job,_script_scope=scope)
            story={} if episode.isdecimal() else None
            script = Path(job["script"])
            script_state = job.get('_script_state') or file_state(script)
            scenes,lines=get_dialogue(script,episode,job.get("require_episode_heading",False),
                                      neighbors=story,scope=scope)
            if story is not None:
                # decisions() replaces text in-place with the actual dialogue.
                # Keep the same screenplay snapshot for every reverse lookup.
                story[int(episode)]=[dict(row) for row in lines]
            rows=source_rows if source_rows is not None else gather(job,work)
            _verify_inputs(rows, script, script_state)
        print(f"已读取第{job['episode']}集，共{len(lines)}句对白、{len(rows)}条素材",flush=True)
        if any('units' not in row for row in rows):
            with stage(report,'识别对白和定位词时码'):
                from score_speech import edit_options
                speech(rows,root,force_cpu=job.get('_planning_cpu',False),**edit_options(job,work))
        else:
            report['shared_speech_evidence']=True
        from cut_decisions import assemble, decisions
        with stage(report,'选择连续对白素材'):
            groups=decisions(rows,lines,report,job=job,work=work)
        from episode_context import attach_edit_context
        from dialogue_prosody import annotate
        with stage(report,'核对对白停顿与语气'):
            annotate(job,rows,groups,lines,report)
            attach_edit_context(job,lines,groups,story)
        from picture_join import observe_sources
        with stage(report,'逐帧标注原片切点及动作连续性'):
            observe_sources(job,rows,report)
        with stage(report,'核对有动作余量的镜头'):
            if is_api(job.get('model_profile')):
                import api_overview
                report['visual_intake']=api_overview.run(job,work,rows,lines,groups,story,report)
            else:
                report['visual_intake']=visual(job,rows,"\n".join(scenes),work,report["warnings"],groups=groups)
        with stage(report,'组接画面、字幕和声音'):
            result=assemble(dict(job,_sound_script=story if job.get('sfx_file') or job.get('sfx_candidates') else None),
                            work,rows,lines,report,groups=groups)
        report['selected_source_versions'] = _verify_inputs(
            rows, script, script_state, extra=job.get('_picture_fix_sources'),
            selected=[*result['segments'], *result.get('dialogue_segments', ())])
        report.update(status="ready",script_lines=len(lines),subtitle_count=len(result["subtitles"]),
                      fps=25,picture_frames=result["timeline_frames"])
        save(report_path,report)
        return result
    except Exception as exc:
        report.update(status="failed",reason=str(exc))
        save(report_path,report)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--job",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    save(args.work/"handoff.json",plan(json.loads(args.job.read_text(encoding="utf-8-sig")),args.work))
