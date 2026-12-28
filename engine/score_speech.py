"""Finish the portable ASR pass before reserving GPU memory for picture analysis."""
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    # The portable Python is isolated and does not add the script folder under -I.
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import local_evidence as evidence
from native.state import CancelledError,check_cancel


def _run(job,work,rows,root):
    """Transfer cache references, never the full job or its API settings."""
    packet=dict(root=str(root),items=[
        dict(cache=str(r['cache']),duration=r['duration'],name=Path(r['path']).name) for r in rows])
    message=json.dumps(packet,ensure_ascii=False,allow_nan=False).encode('utf-8')
    command=[sys.executable,'-I','-B','-X','utf8','-u',str(Path(__file__).resolve()),'--speech']
    check_cancel(job,work)
    with subprocess.Popen(command,stdin=subprocess.PIPE,env={**os.environ,**evidence.local_env(root)},
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as child:
        try:
            try:
                child.communicate(input=message,timeout=.5)
            except subprocess.TimeoutExpired:
                # On Windows the first communicate has already closed stdin.
                # Poll the owned process only, leaving Resolve and other jobs alone.
                while child.poll() is None:
                    check_cancel(job,work)
                    try:
                        child.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
    check_cancel(job,work)
    if child.returncode:
        raise RuntimeError(f'独立语音进程退出码 {child.returncode}')


def edit_options(job,work):
    """Keep PyTorch's CUDA context out of the long-lived local editing process."""
    from model_policy import bundled_local
    if (job.get('_planning_cpu') or os.environ.get('XIAOZHI_AUTOEDIT_DEVICE', '').lower() == 'cpu'
            or not bundled_local(job)):
        return {}
    return {'transcriber': isolated(job,work)}


def isolated(job,work):
    """The existing speech() reader deduplicates rows and skips completed caches."""
    def run(rows,root,*,force_cpu=False):
        if force_cpu or any(Path(row['wav'])!=Path(row['cache'])/'source.wav' for row in rows):
            return evidence.recognize(rows,root,force_cpu=force_cpu)
        try:
            print('语音识别 · 独立进程核对对白与字音时码',flush=True)
            initial=evidence._speech_models(root)
            _run(job,work,rows,root)
            models=evidence._speech_models(root)
            if models!=initial:
                raise ValueError('识别期间语音模型发生变化，必须重新核对')
            verified=[evidence._speech_units(row,models) for row in rows]
            if any(units is None for units in verified):
                raise ValueError('字音时码的来源或范围未通过复核')
        except CancelledError:
            raise
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
            check_cancel(job,work)
            print(f'独立语音识别未完成，使用原有流程核对未完成部分 · {str(error)[:120]}',flush=True)
            return evidence.speech(rows,root,force_cpu=force_cpu)
        for row,units in zip(rows,verified):
            row['units']=units
        print('语音识别 · 进程已退出，已复核字音时码',flush=True)
    return run


def _main():
    if sys.argv[1:]!=['--speech']:
        raise SystemExit(2)
    packet=json.load(sys.stdin.buffer)
    root=Path(packet['root'])
    rows=[]
    for item in packet['items']:
        cache=Path(item['cache'])
        rows.append(dict(path=item['name'],duration=item['duration'],cache=cache,wav=cache/'source.wav'))
    evidence.speech(rows,root)


if __name__=='__main__':
    _main()
