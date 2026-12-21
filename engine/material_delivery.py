"""Deliver selected versions directly from the current, user-editable timelines."""
from datetime import datetime
from contextvars import ContextVar
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import time
import uuid


VERSIONS = {
    "master": ("final", "成片"),
    "no_subtitles": ("no_subtitles", "无字幕"),
    "no_music": ("no_music", "无音乐"),
    "no_music_no_subtitles": ("no_music_no_subtitles", "无音乐无字幕"),
    "srt": ("source_srt", "源SRT"),
}
MIN_VIDEO_BITRATE = 7_000_000
_COMMAND_CONTROL = ContextVar('material_delivery_control', default=None)


def _run(args):
    control = _COMMAND_CONTROL.get()
    if control:
        control[0]()
    process = subprocess.Popen([str(arg) for arg in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline, next_status = time.monotonic() + 1800, 0
    try:
        while True:
            if control:
                control[0]()
                if time.monotonic() >= next_status:
                    try:
                        control[1]()
                    except Exception:
                        pass  # UI notification must not revoke a valid encoding.
                    next_status = time.monotonic() + 2
            if time.monotonic() >= deadline:
                raise RuntimeError(f'{Path(args[0]).stem} 处理超时，已停止本次处理')
            try:
                stdout, stderr = process.communicate(timeout=.5)
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        process.terminate()
        try:
            process.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        raise
    if process.returncode:
        detail = stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"{Path(args[0]).stem} 处理失败 {detail[-1500:]}")
    return stdout


def _video_receipt(probe, path, baseline):
    # One open file supplies both the stream clock and the measured packet
    # sizes. The first video track need not have stream index zero.
    fields = ("stream=index,codec_type,codec_name,width,height,sample_rate,duration_ts,"
              "time_base,avg_frame_rate,bit_rate:packet=stream_index,size")
    info = json.loads(_run([probe, "-v", "error", "-show_entries", fields, "-of", "json=compact=1", path]))
    video = next((s for s in info.get("streams", ()) if s["codec_type"] == "video"), {})
    audio = next((s for s in info.get("streams", ()) if s["codec_type"] == "audio"), {})
    frames = baseline["end"] - baseline["start"]
    if (video.get("codec_name"), video.get("width"), video.get("height"),
            audio.get("codec_name"), audio.get("sample_rate")) != (
            "h264", baseline["width"], baseline["height"], "aac", "48000"):
        raise RuntimeError("成片视频编码、画幅或 48 kHz AAC 音轨与时间线交付设置不符")
    duration = int(video["duration_ts"]) * Fraction(video["time_base"])
    if Fraction(video["avg_frame_rate"]) != 25 or duration != Fraction(frames, 25):
        raise RuntimeError(f"成片时长或帧率与分集时间线不符，预期 {frames} 帧、25 fps")
    count = total = 0
    for packet in info.get("packets", ()):
        if packet["stream_index"] == video["index"]:
            count += 1
            total += int(packet["size"])
    if count != frames:
        raise RuntimeError(f"成片视频帧数不符，预期 {frames} 帧、实测 {count} 帧")
    actual_rate = int(total * 8 / duration)
    reported_rate = int(video.get("bit_rate") or actual_rate)
    return {"bitrate": min(actual_rate, reported_rate), "packet_bitrate": actual_rate,
            "stream_bitrate": reported_rate, "frames": frames}


def _pcm_hash(ffmpeg, path):
    return _run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:a:0",
                 "-c:a", "pcm_f32le", "-f", "hash", "-hash", "sha256", "pipe:1"]).decode().strip()


def _prepare_video(job, path, baseline, audio_reference=None):
    receipt = _video_receipt(job["ffprobe"], path, baseline)
    transcode = receipt["bitrate"] < MIN_VIDEO_BITRATE
    if not transcode and audio_reference is None:
        return receipt
    staged = Path(path).with_name("delivery-" + uuid.uuid4().hex + ".mp4")
    try:
        command = [job["ffmpeg"], "-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-i", path]
        if audio_reference is not None:
            command.extend(["-i", audio_reference])
        command.extend(["-map", "0:v:0", "-map", "1:a:0" if audio_reference is not None else "0:a:0",
                        "-map_metadata", "0"])
        if transcode:
            # Full initial VBV and filler keep short, static shots above the floor.
            command.extend(["-c:v", "libx264", "-preset", "veryfast", "-threads", "8", "-b:v", "10000k",
                            "-minrate", "10000k", "-maxrate", "10000k", "-bufsize", "20000k", "-x264-params",
                            "nal-hrd=cbr:vbv-init=1.0:filler=1", "-pix_fmt", "yuv420p"])
        else:
            command.extend(["-c:v", "copy"])
        _run([*command, "-c:a", "copy", "-movflags", "+faststart", staged])
        final = _video_receipt(job["ffprobe"], staged, baseline)
        if final["bitrate"] < MIN_VIDEO_BITRATE:
            raise RuntimeError(f"成片视频流实测 {final['bitrate']} bit/s，低于 7 Mbps")
        if audio_reference is not None:
            digest = _pcm_hash(job["ffmpeg"], staged)
            if digest != _pcm_hash(job["ffmpeg"], audio_reference):
                raise RuntimeError("同一集相同配乐版本的解码音轨不一致")
            final.update(audio_reference=str(audio_reference), audio_pcm_sha256=digest)
        os.replace(staged, path)
        return dict(final, native_bitrate=receipt["bitrate"])
    finally:
        staged.unlink(missing_ok=True)


def _batch_directory(destination):
    if not str(destination or "").strip() or not Path(destination).is_absolute():
        raise ValueError("请选择物料输出文件夹")
    root = Path(destination).resolve()
    root.mkdir(exist_ok=True, parents=True)
    folder = root / ("物料_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    folder.mkdir()
    return folder


def _issue_message(issue):
    code = issue.get("code")
    if code == "unresolved_track_roles":
        return f"请核对并标明轨道“{issue['name']}”的用途，混合轨上的音乐或字幕需分轨或确认片段角色"
    if code == "video_requires_25_fps":
        return "导出视频需要 25 fps 时间线；工程默认帧率不同时，请选择已使用独立 25 fps 设置的时间线"
    if code == "subtitle_selection_or_content":
        return "请核对原生字幕轨是否有内容、选中的字幕是否启用，且交付轨唯一。 " + issue.get("reason", "")
    if code == "nested_content_unreviewed":
        return "保留的嵌套片段可能带有内嵌字幕或音乐，请检查物料"
    return str(issue.get("reason") or code or issue)


def export_materials(job, work, manager, project, targets, versions, destination, on_progress):
    # The caller holds the toolbox Resolve lock and SDK import context.
    import material_export as native

    if not isinstance(versions, (list, tuple)):
        raise ValueError("请选择有效的物料版本")
    selected = list(dict.fromkeys(versions))
    if not selected or any(key not in VERSIONS for key in selected):
        raise ValueError("请选择有效的物料版本")
    targets = [(int(episode), timeline) for episode, timeline in targets]
    episodes = [episode for episode, _ in targets]
    if not episodes or len(set(episodes)) != len(episodes) or min(episodes) < 1:
        raise ValueError("物料集号为空、重复或无效")
    app = native.connect()
    uid = native._uid(project)
    native.current_project(app, project.GetName(), uid)
    if native._uid(manager.GetCurrentProject()) != uid or project.IsRenderingInProgress():
        raise RuntimeError("当前工程已切换或正在渲染，无法开始物料导出")
    aliases = {VERSIONS[key][0]: key for key in selected}
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    native.check_cancel_file(work)
    from export_recovery import recover_before_delivery
    recover_before_delivery(native, app, project, on_progress)
    native.check_cancel_file(work)
    report_path = work / ("物料核对_" + uuid.uuid4().hex[:8] + ".json")
    with native._project_guard(uid) as state_directory:
        directory = _batch_directory(destination)
        for key in selected:
            (directory / VERSIONS[key][1]).mkdir()
        inventory = {"schema_version": native.SCHEMA_VERSION, "project": {
            "name": project.GetName(), "uid": uid, "fps": native._project_fps(project)},
            "timelines": [], "inspection_issues": [], "independent_timelines": []}
        overrides = {"reviewed": True, "timelines": {}}
        previous = project.GetCurrentTimeline()
        try:
            for episode, timeline in targets:
                native.check_cancel_file(work)
                try:
                    native._select_timeline(project, timeline)
                    row = native.inspect_timeline(timeline)
                    inventory["timelines"].append(row)
                    if native._uses_custom_settings(timeline):
                        inventory["independent_timelines"].append(row["uid"])
                    overrides["timelines"][row["uid"]] = {"episode": episode}
                except Exception as exc:
                    inventory["inspection_issues"].append({"episode": episode, "reason": str(exc)})
        finally:
            if previous:
                native.current_project(app, project.GetName(), uid)
                native._select_timeline(project, previous)
        plan = native.create_plan(inventory, materials_root=directory, episodes=episodes,
                                  overrides=overrides, variants=aliases)

        order = {t["id"]: i for i,t in enumerate(plan["jobs"])}
        active_task = [None]
        def progress(task, phase='prepare', raw=None):
            active_task[0] = task
            if not on_progress:
                return
            label = VERSIONS[aliases[task["variant"]]][1]
            message, fraction = {'prepare':('正在准备',0), 'render':('达芬奇正在渲染',.05),
                'restore':('正在恢复时间线',.82), 'validate':('正在校验成片画面与声音',.88),
                'cleanup':('正在核对渲染队列',.98)}[phase]
            if phase=='render':
                try:
                    pct = max(0,min(100,int(float(str(raw).strip('%')))))
                    fraction += pct * .0075
                    message += f' {pct}%'
                except (ValueError,TypeError,OverflowError):
                    pass
            i = order[task["id"]]
            percent = round(5 + 93*(i+fraction)/len(order))
            on_progress(task["episode"],f'{label}（{i+1}/{len(order)}）· {message}',percent,phase)

        # Independent Resolve renders can dither their audio differently.
        # Only a successfully published sibling from this invocation can supply its mix.
        audio_sources = {}

        def mix_key(task):
            return (task["episode"], task["timeline_uid"], task["variant"] in ("final", "no_subtitles"))

        def remember_mix(task, published):
            audio_sources.setdefault(mix_key(task), published)

        check_cancel = lambda: native.check_cancel_file(work)
        token = _COMMAND_CONTROL.set((check_cancel, lambda: progress(active_task[0], 'validate')))
        try:
            report = native._run_plan_unlocked(app, plan, report_path, 1800, state_directory,
                report_only=True, on_job=progress, on_stage=progress, ffmpeg=job.get("ffmpeg"),
                check_cancel=check_cancel, on_video_published=remember_mix, prepare_video=lambda path, task:
                    _prepare_video(job, path, task["baseline"], audio_sources.get(mix_key(task))))
        finally:
            _COMMAND_CONTROL.reset(token)
    files, issues, warnings = [], [], []
    for issue in report["issues"]:
        issues.append({"episode": issue.get("episode"), "message": _issue_message(issue)})
    for row in report["jobs"]:
        ident = {"episode": row["episode"], "version": aliases[row["variant"]]}
        cleanup = row.get('render_queue_cleanup') or {}
        cleanup_warning = cleanup.get('manual_instruction') or ('请在交付页核对本次渲染任务 '+str(cleanup.get('render_job_uid')))
        if row["status"] not in ("exported", "exported_with_warnings"):
            reasons = [_issue_message(i) for i in row.get("issues", [])]
            if row.get("recovery_error"):
                reasons.append("时间线恢复失败 " + row["recovery_error"])
            if cleanup.get('status') == 'warning':
                reasons.append(cleanup_warning)
            issues.append(dict(ident, message="；".join(reasons) or row.get("reason") or row["status"]))
            continue
        file = dict(ident, path=row["target"])
        if "video_delivery" in row:
            file["bitrate"] = row["video_delivery"]["bitrate"]
        files.append(file)
        reasons = list(dict.fromkeys(_issue_message(i) for i in row.get("quality_warnings", [])))
        if row.get("audio_validation", {}).get("status") in ("failed", "unverified"):
            reasons.append("音量峰值或音轨计量待复核")
        if row.get("render_queue_cleanup", {}).get("status") == "warning":
            reasons.append(cleanup_warning)
        if row.get('notification_warnings'):
            reasons.append('部分进度信息未能写入，已完成文件和恢复结果已保留')
        if reasons:
            warnings.append(dict(ident, message="；".join(reasons)))
    count = len(episodes) * len(selected)
    if len(files) < count and not issues:
        issues.append({"message": f"已完成 {len(files)}/{count} 项，详见物料核对"})
    status = "complete" if len(files) == count and not issues else ("partial" if files else "failed")
    if report.get('cancelled'):
        status = 'failed'
    warnings.extend({'message':message} for message in report.get('persistence_warnings', []))
    return {"files": files, "issues": issues, "warnings": warnings, "status": status,
            "cancelled": bool(report.get('cancelled')),
            "directory": str(directory), "report": str(report_path)}
