"""Render the local timeline and verify its fitted single-line caption export."""
from contextlib import ExitStack
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import ImageFont
from .state import check, write


def render_clean(project, work):
    check(not project.IsRenderingInProgress(),'达芬奇正在渲染')
    check(project.LoadRenderPreset('H.264 Master') and project.SetCurrentRenderMode(1)
          and project.SetCurrentRenderFormatAndCodec('mp4','H264'),'无法选用本机 H.264 渲染设置')
    output=work/'native_clean.mp4'
    check(not output.exists(),'本任务渲染文件已存在')
    check(project.SetRenderSettings(dict(SelectAllFrames=True,TargetDir=str(work),CustomName=output.stem,
          UseUniqueFilenames=False,ExportVideo=True,ExportAudio=True,FormatWidth=1080,FormatHeight=1920,
          FrameRate=25,ExportSubtitle=False,AudioCodec='aac',AudioSampleRate=48000,Quality=12000)),'设置渲染范围失败')
    job=check(project.AddRenderJob(),'无法建立渲染任务')
    check(project.StartRendering([job]),'无法开始渲染')
    while project.IsRenderingInProgress():
        time.sleep(1)
    status=project.GetRenderJobStatus(job)
    check(status.get('JobStatus')=='Complete' and output.is_file(), '达芬奇渲染失败 '+str(status))
    write(work/'渲染记录.json',status)
    return output


def clock(frame):
    hs=int(frame)*4
    return f'{hs//360000}:{hs//6000%60:02}:{hs//100%60:02}.{hs%100:02}'


def subtitle_file(work,cues,font_path):
    fonts=work/'fonts'
    fonts.mkdir()
    shutil.copyfile(font_path,fonts/font_path.name)
    font=ImageFont.truetype(str(font_path),69)
    header='''[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Speaker,Source Han Sans CN,69,&H00FFFFFF,&H00FFFFFF,&H10090909,&H70000000,0,0,0,0,100,100,0,0,1,3,0.6,2,62,62,334,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
'''
    events=[]
    for cue in cues:
        text=cue['name']
        check(text and not set('{}\\\n\r')&set(text),'字幕含无法安全排印的字符')
        size=min(69,int(69*940/max(1,font.getlength(text))))
        check(size>=42,'字幕行过长，请缩短单行字幕：'+text)
        style=f'{{\\fs{size}}}' if size!=69 else ''
        events.append(f"Dialogue: 0,{clock(cue['start'])},{clock(cue['end'])},Speaker,,0,0,0,,{style}{text}")
    (work/'review.ass').write_text(header+'\n'.join(events)+'\n',encoding='utf-8-sig')


def verify_captions(ffmpeg,work,source,output,cues):
    if not cues:
        return []
    positions=[(item['start']+item['end'])//2 for item in cues]
    select='+'.join(f'eq(n\\,{n})' for n in positions)
    records=[]
    shape=(340,1080)
    with ExitStack() as stack:
        procs=[]
        for idx,(path,ass) in enumerate(((source,False),(source,True),(output,False))):
            prefix='ass=review.ass:fontsdir=fonts,' if ass else ''
            filt=work/f'captions_{idx}.filter'
            filt.write_text(prefix+'select='+select+',crop=1080:340:0:1370,format=gray',encoding='utf8')
            proc=subprocess.Popen([ffmpeg,'-nostdin','-v','error','-threads','2','-i',str(path),'-filter_threads','2',
                  '-filter_script:v',filt.name,'-fps_mode','passthrough','-threads','1','-f','rawvideo','pipe:1'],
                  cwd=work,stdout=subprocess.PIPE)
            stack.callback(proc.wait)
            stack.callback(proc.kill)
            stack.callback(proc.stdout.close)
            procs.append(proc)
        for cue,frame in zip(cues,positions):
            frames=[]
            for proc in procs:
                raw=proc.stdout.read(shape[0]*shape[1])
                check(len(raw)==shape[0]*shape[1],'字幕验片未解码至预期帧')
                frames.append(np.frombuffer(raw,np.uint8).reshape(shape).astype(np.int16))
            clean,expected,actual=frames
            mask=np.abs(expected-clean)>65
            yy,xx=np.where(mask)
            check(len(xx)>=80,'字幕未显示 '+cue['name'])
            fidelity=float((np.abs(actual[mask]-expected[mask])<=30).mean())
            check(xx.min()>=45 and xx.max()<=1035 and yy.max()-yy.min()<105 and fidelity>=.92,
                  '字幕安全区或字形核验失败 '+cue['name'])
            records.append(dict(text=cue['name'],frame=frame,fidelity=round(fidelity,4)))
        for proc in procs:
            check(proc.stdout.read(1)==b'' and proc.wait()==0,'字幕核验解码器异常')
    return records


def output_review(job,work,native,output,state):
    ff=str(job['ffmpeg'])
    cues=[i for tr in state['tracks'] if tr['kind']=='subtitle' for i in tr['items'] if i['enabled']]
    if cues:
        font=Path(job['plugin_scripts']).parent/'assets/bundled/fonts/SourceHanSansCN-Normal.otf'
        subtitle_file(work,cues,font)
        with (work/'观看版编码.log').open('wb') as log:
            subprocess.run([ff,'-nostdin','-n','-hide_banner','-i',str(native),'-map','0:v:0','-map','0:a:0',
                    '-vf','ass=review.ass:fontsdir=fonts','-c:v','libx264','-preset','veryfast','-crf','17','-threads','8',
                    '-pix_fmt','yuv420p','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',
                    '-color_range','tv','-c:a','copy','-movflags','+faststart',str(output)],cwd=work,stderr=log,check=True)
    else:
        shutil.copyfile(native,output)
    verified=verify_captions(ff,work,native,output,cues)
    metadata=json.loads(subprocess.check_output([str(job['ffprobe']),'-v','error','-show_streams','-of','json',str(output)]))
    video=next(s for s in metadata['streams'] if s['codec_type']=='video')
    audio=next(s for s in metadata['streams'] if s['codec_type']=='audio')
    check((video['width'],video['height'],video['r_frame_rate'],video['codec_name'],int(video['nb_frames']),audio['codec_name'])
          ==(1080,1920,'25/1','h264',state['duration'],'aac'),'视频编码、画幅、时长或声音格式不符')
    hashes=[subprocess.check_output([ff,'-nostdin','-v','error','-i',str(f),'-map','0:a:0','-c','copy','-f',
                                     'hash','-hash','sha256','pipe:1']).decode().strip() for f in (native,output)]
    check(hashes[0]==hashes[1],'观看版音轨与原生渲染不一致')
    subprocess.run([ff,'-nostdin','-v','error','-xerror','-i',str(output),'-map','0:v:0','-map','0:a:0','-f','null','-'],check=True)
    write(work/'样片核对.json',dict(frames=state['duration'],subtitles=verified,encoded_audio=hashes[0]))
