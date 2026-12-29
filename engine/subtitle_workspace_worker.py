"""Run the original subtitle and end-frame pipelines in a private, offline worker."""

import argparse
import base64
from contextlib import contextmanager, ExitStack
import json
import msvcrt
import os
from pathlib import Path
import sys
import threading
import traceback

from subtitle_workspace import RESPONSE_PREFIX
from shared_tail import _root_tail_id, _tail_uid, _verify_tail_aliases
from timeline_catalog import TimelineCatalog


@contextmanager
def _store_lock(data):
    with (data / "workspace.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("另一窗口已打开当前便携目录的字幕尾帧工作区。") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _local_file(value, suffix, label):
    path = Path(str(value or "").strip().strip('"')).expanduser()
    if not path.is_absolute() or path.suffix.casefold() != suffix or not path.is_file():
        raise ValueError(f"请选择有效的{label}（{suffix}）。")
    return path.resolve(strict=True)


def _project_tail(root):
    # Keep the legacy project convention, but never search episode bins by
    # basename alone. Both tracks of the overlay use the same MOV.
    def named(folder):
        return [item for item in folder.GetClipList() or [] if item.GetName() == "尾帧.mov"]

    matches = named(root)
    if not matches:
        matches = [item for folder in root.GetSubFolderList() or [] if folder.GetName() == "尾帧"
                   for item in named(folder)]
    if matches:
        source = _local_file(matches[0].GetClipProperty("File Path"), ".mov", "工程尾帧素材")
        if len(matches) > 1:
            _verify_tail_aliases(matches, source)
        return source
    return None


def _write_review_markers(timeline, cues, selection):
    """Annotate only the verified, staged copy, using timeline-relative frames."""
    from native import markers

    skipped = set(selection["skipped_cue_indices"])
    issues = []
    for flag in selection["review_audit"]["flagged"]:
        index = flag["cue_idx"]
        cue = cues[index]
        title = {
            "SCRIPT_ADOPTED": "字幕按剧本校正",
            "SCRIPT_DIFF": "字幕与剧本有差异",
            "SCRIPT_UNMATCHED": "请核对剧本集数",
            "WARN_BAD_BREAK": "字幕断句",
            "WARN_ALIGN_FAILED": "字幕对齐",
        }.get(flag.get("code"), "字幕时码")
        if index in skipped:
            title = "该条字幕未写入"
        detail = flag.get("detail") or "请回听对白并检查字幕。"
        issues.append({"frame": cue["start_frame"], "title": title,
                       "note": f"第 {index + 1} 条「{cue['text']}」\n{detail}"})
    if not issues:
        return 0
    receipt = markers.apply(timeline, issues)
    markers.verify(timeline, receipt, "reimported")
    return receipt["marker_count"]


def _directory(bridge, catalog, refresh=False):
    with bridge.project_scope() as (_, project, _):
        result = catalog.overview(project, refresh=refresh)
        if bridge.current_project_id() != result["project_id"]:
            catalog.clear()
            raise ValueError("读取期间达芬奇工程已切换，请刷新时间线。")
        return result


class WorkspaceActions:
    def __init__(self, kit, native_access, bundled_tail, catalog=None):
        self.kit = kit
        self.native_access = native_access
        self.bundled_tail = bundled_tail
        self.catalog = catalog

    @property
    def busy(self):
        with self.kit._gate:
            return bool(self.kit._active)

    def _require_idle(self):
        if self.busy:
            raise RuntimeError("请等待当前字幕尾帧任务结束。")

    def _overview(self, p, *, score=False):
        self._require_idle()
        with self.native_access():
            presets = {} if score else self.kit.list_presets()
            current = _directory(self.kit.bridge, self.catalog, p.get("refresh") is True)
        if not score:
            current = {**current, 'save_unconfirmed_locks': self.kit.save_unconfirmed_locks()}
        return {**current, **presets}

    def _details(self, p):
        if not p.get("project_id") or not p.get("catalog_revision"):
            raise ValueError("请先刷新时间线再读取对白轨道。")
        with self.kit.bridge.project_scope(p["project_id"]) as (app, project, _):
            result = self.catalog.selection(project, p, display=True, app=app)
            if self.kit.bridge.current_project_id() != p["project_id"]:
                raise ValueError("读取轨道时达芬奇工程已切换，请刷新时间线。")
            return result

    def _parse(self, path):
        source = Path(str(path or "").strip().strip('"')).expanduser()
        if not source.is_absolute():
            raise ValueError("请选择本地剧本文件。")
        result = self.kit.parse_script(path=str(source))
        titles = result.get("episode_titles", {})
        if not any(result["episodes"].values()):
            raise ValueError("剧本里没有读到可配对的分集对白。")
        return {
            "id": result["script_id"], "filename": source.name, "mapping": result["mapping"],
            "episodes": [{"key": key, "title": titles.get(key) or f"第 {key} 集"}
                         for key in result["episodes"]],
        }

    def _tail_media(self, pool, filename):
        root = pool.GetRootFolder()
        root_id = _tail_uid(root)
        source = _local_file(filename or _project_tail(root) or self.bundled_tail, ".mov", "尾帧素材")
        existing = _root_tail_id(root, source)
        if existing:
            return existing
        previous = pool.GetCurrentFolder()
        previous_id = _tail_uid(previous)
        try:
            if previous_id != root_id and not pool.SetCurrentFolder(root):
                raise RuntimeError("无法选中主媒体夹根目录。")
            if _tail_uid(pool.GetCurrentFolder()) != root_id:
                raise RuntimeError("导入尾帧素材前媒体夹已切换，请重试。")
            imported = pool.ImportMedia([str(source)]) or []
            if len(imported) != 1 or _tail_uid(imported[0]) != _root_tail_id(root, source):
                raise RuntimeError("主媒体夹根目录未找到本次导入的尾帧原件，请确认其位于根目录后重试。")
            return _tail_uid(imported[0])
        finally:
            if previous_id != root_id and _tail_uid(pool.GetCurrentFolder()) == root_id:
                if not pool.SetCurrentFolder(previous) or _tail_uid(pool.GetCurrentFolder()) != previous_id:
                    raise RuntimeError("无法恢复导入尾帧前选中的媒体夹。")

    def _submit(self, p):
        kind = p.get("kind")
        if kind not in ("subtitles", "endframe", "pipeline"):
            raise ValueError("请选择制作内容。")
        selected = p.get("timelines")
        if not isinstance(selected, list) or not 1 <= len(selected) <= 250:
            raise ValueError("请选择要制作的时间线。")
        track = p.get("dialogue_track") or 0
        if type(track) is not int or track < 0:
            raise ValueError("请选择有效的对白音轨。")
        with self.kit.bridge.project_scope(p.get("project_id")) as (app, project, pool):
            if self.catalog is not None:
                timeline_set = self.catalog.selection(project, p, audio=kind != "endframe" and bool(track), app=app)
            else:
                timeline_set = self.kit.list_timelines()
            available = {row["id"]: row for row in timeline_set["timelines"]}
            if not p.get("project_id") or timeline_set["project_id"] != p["project_id"]:
                raise ValueError("达芬奇工程已切换，请刷新时间线。")
            if any(identity not in available for identity in selected):
                raise ValueError("所选时间线已变化，请刷新后重选。")
            if kind != "endframe" and track and any(not any(
                row["index"] == track and row["enabled"] and row["clip_count"] > 0
                for row in available[identity]["audio_tracks"]
            ) for identity in selected):
                raise ValueError(f"部分所选时间线的 A{track} 轨为空或已停用。")
            pre_roll = p.get("pre_roll_sec", .88)
            if type(pre_roll) not in (int, float) or not 0 <= pre_roll <= 5:
                raise ValueError("尾帧叠画提前量应为 0 到 5 秒。")
            profile = {"subtitle": {}, "endframe": {"pre_roll_sec": pre_roll}}
            if kind != "endframe" and p.get("preset"):
                profile["subtitle"]["preset_name"] = p["preset"]
            payload = {
                "timelines": selected, "profile": profile,
                "commit_mode": "auto_clean" if p.get("auto_write") else "review",
                "overwrite_policy": "archive_owned",
            }
            if self.catalog is not None:
                payload.update(project_id=p["project_id"], catalog_revision=timeline_set["catalog_revision"],
                               timeline_names={key: available[key]["name"] for key in selected})
            if kind != "endframe":
                payload.update(
                    dialogue_tracks=[track] if track else [],
                    script_id=p.get("script_id") or None, script_mapping=p.get("script_mapping") or {},
                    vocal_separation=bool(p.get("vocal_separation")),
                )
                if p.get("script_id"):
                    script = self.kit.get_script(p["script_id"])
                    matched = {**script["mapping"], **payload["script_mapping"]}
                    if any(identity not in matched for identity in selected):
                        raise ValueError("有时间线还未配对剧本，请为对应时间线选择集数或「仅听写」。")
                    for identity in selected:
                        key = matched[identity]
                        if key is not None and not script["episodes"].get(str(key)):
                            raise ValueError(f"第 {key} 集没有读到对白，请核对剧本或明确选择「仅听写」。")
                    payload["script_mapping"] = {identity: matched[identity] for identity in selected}
            # Before importing even a shared tail asset, require an eligible source.
            self.kit.check_submission(timeline_set['project_id'], selected)
            if kind != "subtitles":
                if self.catalog is not None and self.kit.bridge.current_project_id() != p["project_id"]:
                    raise ValueError("导入尾帧前达芬奇工程已切换，请刷新时间线。")
                payload["overlay_media_pool_id"] = self._tail_media(pool, p.get("tail"))
            return self.kit.submit(kind, payload)

    def execute(self, action, p):
        if action in {"overview", "score_context"}:
            return self._overview(p, score=action == "score_context")
        if action in {"parse_script", "timeline_details", "start", "adjust_tail"}:
            self._require_idle()
            with self.native_access():
                if action == "timeline_details":
                    return self._details(p)
                if action == "parse_script":
                    result = self._parse(p.get("path"))
                    if p.get("project_id") and (self.kit.bridge.current_project_id() != p["project_id"]
                            or self.catalog.project_id != p["project_id"]
                            or p.get("catalog_revision") not in (None, self.catalog.revision)):
                        raise ValueError("读取剧本时工程或时间线已变化，请刷新时间线。")
                    return result
                if action == "start":
                    return self._submit(p)
                return self.kit.adjust_endframe(p["job_id"], p["episode"], p["offset"])
        if action == 'acknowledge_save':
            self._require_idle()
            with self.native_access():
                return self.kit.acknowledge_save(p)
        if action == "recent":
            return self.kit.list_jobs(limit=12)
        job_id = p["job_id"]
        if action == "poll":
            events = self.kit.list_events(job_id, p.get("after", 0))
            job = self.kit.get_job(job_id)
            return {"job": job, "events": events, 'save_unconfirmed_locks': job['save_unconfirmed_locks']}
        if action == "cancel":
            return self.kit.cancel_job(job_id)
        if action in {"commit", "retry", "save_cue"}:
            self._require_idle()
            if action == "commit":
                episodes, stage = p["episodes"], p["stage"]
                return self.kit.commit_job(job_id, {
                    "episodes": episodes, "stage": stage, "overwrite_policy": "archive_owned",
                    "force": bool(p.get("force") and stage == "endframe" and len(episodes) == 1),
                })
            if action == "retry":
                return self.kit.retry_episode(job_id, p["episode"])
            return self.kit.patch_cues(job_id, p["episode"], p["changes"])
        if action == "cues":
            return self.kit.get_cues(job_id, p["episode"])
        if action == "thumb":
            photo = self.kit.get_thumb(job_id, p["episode"])
            if photo.stat().st_size > 2_000_000:
                raise ValueError("尾帧缩略图超过预览大小。")
            mime = "image/png" if photo.suffix.casefold() == ".png" else "image/jpeg"
            return {"image": f"data:{mime};base64," + base64.b64encode(photo.read_bytes()).decode("ascii")}
        raise ValueError("未知的字幕尾帧操作。")


def _configure(args):
    paths = (args.kit, Path(__file__).parent)
    sys.path[:0] = [str(path) for path in paths if str(path) not in sys.path]
    os.environ.update({
        "RESOLVE_KIT_DATA_DIR": str(args.data),
        "RESOLVE_KIT_MODELS_DIR": str(args.component / "autoedit/asr/models"),
        "RESOLVE_KIT_RUNTIME_DIR": str(args.component / "runtime"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    from resolve_kit.config import AppConfig
    resolve_home = Path(args.resolve_home)
    if resolve_home.is_file():
        resolve_home = resolve_home.parent
    dll = resolve_home / "fusionscript.dll"
    return AppConfig(
        resolve_script_lib=str(dll) if args.resolve_home and dll.is_file() else "",
        ffmpeg_path=str(args.component / "runtime/ffmpeg.exe"),
        vocal_sep_model=str(args.component / "autoedit/models/music-vocals.onnx"),
        model_idle_unload_sec=30,
    )


def _make_service(args, *, cfg=None, catalog=None):
    cfg = cfg or _configure(args)
    from native_export import resolve_lock
    from resolve_kit.core.resolve_bridge import guess_episode_number
    from resolve_kit.core.pipeline_subtitles import SubtitlePipeline
    from resolve_kit.service import KitService

    catalog = catalog or TimelineCatalog(guess_episode_number)
    gate = threading.RLock()

    @contextmanager
    def native_access():
        with gate, resolve_lock():
            yield

    class IntegratedKit(KitService):
        def _script_timelines(self):
            return _directory(self.bridge, catalog)["timelines"]

        def _submission_timelines(self, payload):
            with self.bridge.project_scope(payload.get("project_id")) as (_, project, _):
                result = catalog.selection(project, payload)
                if self.bridge.current_project_id() != result["project_id"]:
                    raise ValueError("创建任务前达芬奇工程已切换，请刷新时间线。")
                return result

        def _run(self, job_id, selected, task, cancel, llm, force, conflict, continue_endframe, stage):
            try:
                with native_access():
                    super()._run(job_id, selected, task, cancel, llm, force, conflict, continue_endframe, stage)
            except RuntimeError as error:
                with self._gate:
                    for ep in self._job(job_id)["episodes"]:
                        if ep["ep_key"] in selected and ep["status"] not in ("review", "completed"):
                            self._set_episode(job_id, ep, "review" if ep["plan"] else "failed", error=str(error))
                    self._active.pop(job_id, None)
                    self._settle(job_id)

    class WorkspaceSubtitlePipeline(SubtitlePipeline):
        use_workspace_script = True
        review_marker_writer = staticmethod(_write_review_markers)

    kit = IntegratedKit(cfg, data_dir=args.data)
    kit.subtitles = WorkspaceSubtitlePipeline(kit.bridge, cfg, kit.models)
    tail = args.application / "engine/resolve_components/assets/bundled/tail_template.mov"
    return WorkspaceActions(kit, native_access, tail, catalog)


def main():
    parser = argparse.ArgumentParser()
    for name in ("application", "component", "kit", "data"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resolve-home", default="")
    args = parser.parse_args()
    channel, sys.stdout = sys.stdout, sys.stderr
    cfg = _configure(args)
    from native_export import resolve_lock
    from resolve_kit.core.resolve_bridge import ResolveBridge, guess_episode_number

    catalog = TimelineCatalog(guess_episode_number)
    workspace = directory_bridge = None
    with ExitStack() as stack:
        for line in sys.stdin:
            request = json.loads(line)
            result = {"id": request["id"]}
            try:
                action, payload = request["action"], request["payload"]
                if workspace is None and action == "score_context":
                    # Score-only sessions neither open the subtitle database nor hold its store lock.
                    directory_bridge = directory_bridge or ResolveBridge(cfg)
                    with resolve_lock():
                        data = _directory(directory_bridge, catalog, payload.get("refresh") is True)
                else:
                    if workspace is None:
                        with ExitStack() as opening:
                            opening.enter_context(_store_lock(args.data))
                            workspace = _make_service(args, cfg=cfg, catalog=catalog)
                            opening.callback(workspace.kit.close)
                            stack.enter_context(opening.pop_all())
                            directory_bridge = None
                    data = workspace.execute(action, payload)
                result.update(ok=True, data=data)
            except Exception as error:
                traceback.print_exc()
                result.update(ok=False, error=str(error))
            result["busy"] = bool(workspace and workspace.busy)
            print(RESPONSE_PREFIX + json.dumps(result, ensure_ascii=False), file=channel, flush=True)


if __name__ == "__main__":
    main()
