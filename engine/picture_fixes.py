"""Apply explicit, frame-addressed picture revisions from validated source footage."""
import math
from pathlib import Path


def picture_interval(cut,row,first,last,at,length,reason=None):
    if not 0<=first<last<=row['n'] or length<=0:
        raise ValueError('画面修正超出所选源片范围')
    return dict(cut,path=row['path'],source_fps=float(row['fps']),source_in_s=float(first/row['fps']),
                source_out_s=float(last/row['fps']),record_start_s=at/25,record_length_frames=length,
                why=reason or cut['why'])


def revise(picture,rows,fixes,media_root,report):
    indexed={Path(row['path']).resolve():row for row in rows}
    evidence=[]
    for fix in fixes:
        current=(media_root/fix['from']['path']).resolve()
        replacement=(media_root/fix['source']['path']).resolve()
        if current not in indexed or replacement not in indexed:
            raise ValueError('画面修正须使用已校验的分集素材：'+str(replacement.name))
        original_row,new_row=indexed[current],indexed[replacement]
        original_fps=original_row['fps']
        start=fix['from']['in_frame']
        end=fix['from']['out_frame']
        first=fix['source']['in_frame']
        matches=[]
        for index,cut in enumerate(picture):
            if Path(cut['path']).resolve()!=current:
                continue
            low=round(cut['source_in_s']*original_fps)
            high=round(cut['source_out_s']*original_fps)
            if low<=start<end<=high:
                matches.append((index,cut,low,high))
        if len(matches)!=1:
            raise ValueError(f'画面修正没有匹配唯一剪点：{current.name} 第 {start} 至 {end} 帧')
        index,cut,low,high=matches[0]
        at=round(cut['record_start_s']*25)
        # Resolve converts each trimmed source interval separately. Flooring
        # both retained sides before assigning the middle avoids a one-frame
        # mismatch for inputs such as 30 fps footage on a 25 fps timeline.
        left=math.floor((start-low)*25/original_fps)
        suffix=math.floor((high-end)*25/original_fps)
        right=cut['record_length_frames']-suffix
        frames=right-left
        if frames<=0:
            raise ValueError('画面修正区间未覆盖一帧时间线')
        new_end=first+math.ceil(frames*new_row['fps']/25)
        if math.floor((new_end-first)*25/new_row['fps'])!=frames:
            raise ValueError('替换素材帧率无法在不变速的情况下覆盖指定时间线区间')
        items=[]
        if left:
            items.append(picture_interval(cut,original_row,low,start,at,left))
        items.append(dict(picture_interval(cut,new_row,first,new_end,at+left,frames,fix['reason']),has_audio=False))
        if suffix:
            items.append(picture_interval(cut,original_row,end,high,at+right,suffix))
        picture=[*picture[:index],*items,*picture[index+1:]]
        evidence.append(dict(reason=fix['reason'],previous_source=str(current),previous_frames=[start,end],
                             replacement_source=str(replacement),replacement_frames=[first,new_end],
                             timeline_frames=[at+left,at+right],dialogue='同期声沿用原声轨'))
    report['picture_fixes']=evidence
    return picture
