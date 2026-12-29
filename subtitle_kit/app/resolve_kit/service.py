"""Coordinate persistent batches and the local Resolve and model runtimes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
from pathlib import Path
import shutil
import sqlite3
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from .config import AppConfig, DATA_DIR, LLMSettings, ProfileConfig, SUBTITLE_DRAFT_TEMPLATE
from .config import load_app_config, load_fallback_subtitle_preset
from .core.pipeline_combo import plan_subtitled_endframe
from .core.pipeline_endframe import execute_endframe, plan_endframe
from .core.pipeline_subtitles import _GENERATED_CUE_SOURCES, refresh_script_references, subtitle_has_error
from .core.reference_context import episode_lines
from .core.resolve_bridge import ResolveBridge, ResolveConnectionError, SaveUnconfirmed
from .core.script_parser import SCRIPT_REFERENCE_VERSION, parse_script_text
from .core.timeline_capture import image_digest
from .store import KitStore


class KitError(RuntimeError):
    def __init__(self, status_code: int, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


class _Cancelled(Exception):
    pass


_ACTIVE = {"pending", "queued", "running", "committing"}
_KINDS = {"subtitles", "endframe", "pipeline"}
_MODES = {"review", "auto_clean", "auto_all"}
_CONFLICTS = {"refuse", "archive_owned", "archive"}
_DEFAULT_PROFILE = ProfileConfig().name


class KitService:
    def __init__(
        self, cfg: AppConfig | None = None, *, data_dir: Path | None = None,
        store: KitStore | None = None, bridge: ResolveBridge | None = None,
        model_pool: Any = None, subtitle_pipeline: Any = None,
    ):
        from .core.model_pool import ModelPool
        from .core.pipeline_subtitles import SubtitlePipeline

        self.cfg = cfg or load_app_config()
        self.data_dir = Path(data_dir or DATA_DIR).resolve()
        self.store = store or KitStore(self.data_dir / "kit.sqlite")
        self.bridge = bridge or ResolveBridge(self.cfg)
        self.models = model_pool or ModelPool(self.cfg)
        self.subtitles = subtitle_pipeline or SubtitlePipeline(self.bridge, self.cfg, self.models)
        self._gate = threading.RLock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="resolve-kit")
        self._active: dict[str, threading.Event] = {}
        self._llm_sessions: dict[str, LLMSettings] = {}
        self._closing = False
        self._recover()

    def _recover(self) -> None:
        for job_id in self.store.interrupted_jobs():
            for episode in self.store.get_episodes(job_id):
                if episode["status"] in {"queued", "preparing", "committing"}:
                    prepared = episode["plan"].get("subtitle") or episode["plan"].get("endframe")
                    self._set_episode(
                        job_id, episode, "review" if prepared else "failed",
                        error="服务上次退出时此集尚未完成。请确认工作区后重试。",
                    )
            self._settle(job_id)

    def close(self) -> None:
        with self._gate:
            self._closing = True
            for event in self._active.values():
                event.set()
        self._worker.shutdown(wait=True)
        self.models.release()
        self._llm_sessions.clear()

    def health(self) -> dict[str, Any]:
        asr = self.models.health()
        resolve = self.bridge.health()
        fallback = load_fallback_subtitle_preset()
        return {
            "ok": True,
            "service": "resolve-shortdrama-kit",
            "resolve": resolve,
            "gpu": asr,
            "models": asr,
            "ffmpeg_ready": bool(self.cfg.ffmpeg_path and Path(self.cfg.ffmpeg_path).is_file()),
            "preset": {
                "name": fallback.get("preset_name"),
                "ready": bool(fallback.get("fields_blob_hex")),
                "template_ready": SUBTITLE_DRAFT_TEMPLATE.is_file(),
                "source": "user_db" if resolve.get("user_db_presets") else "builtin",
            },
            "llm": {"configured": bool(self.cfg.llm.enabled and self.cfg.llm.base_url and self.cfg.llm.model)},
        }

    def release_models(self) -> dict[str, Any]:
        with self._gate:
            if self._active:
                raise KitError(409, "JOB_RUNNING", "当前有任务运行，请在任务结束后释放模型。")
            self.models.release()
        return {"ok": True, "models": self.models.health()}

    def list_timelines(self) -> dict[str, Any]:
        try:
            with self.bridge.project_scope() as (_, project, _):
                return {
                    "project_id": self.bridge.current_project_id(),
                    "project_name": project.GetName(),
                    "timelines": self.bridge.list_timelines(),
                }
        except ResolveConnectionError as exc:
            raise KitError(503, "RESOLVE_UNAVAILABLE", str(exc)) from exc

    def list_presets(self) -> dict[str, Any]:
        resolve = self.bridge.health()
        source = load_fallback_subtitle_preset()
        return {
            "presets": resolve.get("user_db_presets", []),
            "fallback": source.get("preset_name"),
            "fallback_ready": bool(source.get("fields_blob_hex")),
        }

    def list_profiles(self) -> dict[str, Any]:
        return {"profiles": [profile.to_dict() for profile in self.store.list_profiles()]}

    def get_profile(self, name: str) -> dict[str, Any]:
        profile = self.store.get_profile(name)
        if profile is None:
            raise KitError(404, "PROFILE_NOT_FOUND", f"没有名为「{name}」的项目配置。")
        return profile.to_dict()

    @staticmethod
    def _profile(payload: dict[str, Any], base: dict[str, Any] | None = None) -> ProfileConfig:
        base = base or ProfileConfig().to_dict()
        try:
            settings = {
                "name": str(payload.get("name", base["name"])).strip(),
                "subtitle": {**base["subtitle"], **(payload.get("subtitle") or {})},
                "endframe": {**base["endframe"], **(payload.get("endframe") or {})},
            }
            profile = ProfileConfig.from_dict(settings)
            sub, end = profile.subtitle, profile.endframe
            if not profile.name or len(profile.name) > 100:
                raise ValueError("配置名称须为 1 至 100 个字符")
            if type(sub.max_visual_chars) is not int or not 1 <= sub.max_visual_chars <= 9:
                raise ValueError("每条字幕须为 1 至 9 个视觉字")
            if type(sub.min_frames) is not int or not 13 <= sub.min_frames <= 240:
                raise ValueError("最短字幕时长须为 13 至 240 帧")
            if not 0 <= sub.gap_snap_sec <= 0.5:
                raise ValueError("字幕贴齐阈值须为 0 至 0.5 秒")
            for cfg in (sub, end):
                if not all(isinstance(s, str) and 0 < len(s.strip()) <= 120 for s in (cfg.target_bin, cfg.name_prefix)):
                    raise ValueError("输出媒体夹和命名前缀不能为空")
                if "/" in cfg.target_bin or "\\" in cfg.target_bin:
                    raise ValueError("输出媒体夹须是媒体池的单个根级文件夹")
            for number in (end.pre_roll_sec, end.zoom_start, end.zoom_end, end.bgm_fade_mult):
                if not math.isfinite(number) or not 0 < number <= 20:
                    raise ValueError("尾帧参数须为 0 至 20 之间的有限正数")
            if end.freeze_duration_override is not None and (
                type(end.freeze_duration_override) is not int or not 1 <= end.freeze_duration_override <= 1200
            ):
                raise ValueError("自定义尾帧长度须为 1 至 1200 帧")
            if not isinstance(end.overlay_path, list) or not end.overlay_path or any(
                not isinstance(part, str) or not part.strip() for part in end.overlay_path
            ):
                raise ValueError("尾帧素材路径须由媒体池路径名称组成")
            for tracks in (sub.dialogue_tracks, end.bgm_tracks):
                if not isinstance(tracks, list) or any(type(i) is not int or i < 1 for i in tracks):
                    raise ValueError("音轨编号须为正整数")
            if type(sub.vocal_separation) is not bool:
                raise ValueError("人声分离需指定开启或关闭")
            return profile
        except (KeyError, TypeError, ValueError) as exc:
            raise KitError(422, "INVALID_PROFILE", str(exc)) from exc

    def save_profile(self, payload: dict[str, Any]) -> dict[str, Any]:
        profile = self._profile(payload)
        self.store.save_profile(profile)
        return profile.to_dict()

    def delete_profile(self, name: str) -> dict[str, Any]:
        if name == _DEFAULT_PROFILE:
            raise KitError(409, "DEFAULT_PROFILE", "默认短剧模板不能删除。")
        if not self.store.delete_profile(name):
            raise KitError(404, "PROFILE_NOT_FOUND", f"没有名为「{name}」的项目配置。")
        return {"ok": True}

    def parse_script(
        self, *, name: str | None = None, data: bytes | None = None, path: str | None = None,
    ) -> dict[str, Any]:
        from .core.script_parser import parse_script_bytes

        try:
            if path is not None:
                source = Path(path).expanduser()
                if not source.is_file() or source.suffix.lower() not in {".docx", ".txt"}:
                    raise ValueError("请选择有效的 .docx 或 .txt 剧本。")
                name = source.name
                with source.open("rb") as stream:
                    data = stream.read(32 * 1024 * 1024 + 1)
            if not name or not data:
                raise ValueError("剧本为空。")
            if len(data) > 32 * 1024 * 1024:
                raise ValueError("剧本文件超过 32 MB。")
            result = parse_script_bytes(Path(name).name, data)
        except (OSError, TypeError, ValueError) as exc:
            raise KitError(422, "INVALID_SCRIPT", str(exc)) from exc
        script_id = self.store.save_script(
            Path(name).name, result.get("raw_text", ""), result["episodes"], result["hotwords"],
        )
        return self._with_script_mapping({**result, "script_id": script_id})

    def _script_timelines(self):
        return self.bridge.list_timelines()

    def _submission_timelines(self, payload):
        return self.list_timelines()

    def _with_script_mapping(self, script: dict[str, Any]) -> dict[str, Any]:
        from .core.script_parser import match_script_episodes

        try:
            timelines = self._script_timelines()
        except ResolveConnectionError:
            timelines = []
        public = {k: v for k, v in script.items() if k not in ("raw_text", "speakers")}
        return {**public, "mapping": match_script_episodes(script["episodes"], timelines)}

    def _saved_script(self, script_id: str) -> dict[str, Any] | None:
        script = self.store.get_script(script_id)
        if script and script["raw_text"]:
            projection = parse_script_text(script["filename"], script["raw_text"])
            script = {**script, **{key: projection[key] for key in (
                "episodes", "episode_titles", "unassigned", "speakers",
            )}}
        return script

    def _script(self, script_id: str) -> dict[str, Any]:
        script = self._saved_script(script_id)
        if script is None:
            raise KitError(404, "SCRIPT_NOT_FOUND", "无法找到这份剧本。")
        return script

    def get_script(self, script_id: str) -> dict[str, Any]:
        return self._with_script_mapping(self._script(script_id))

    def update_script(self, script_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        script = self._script(script_id)
        words = self._hotwords(payload.get("hotwords", script["hotwords"]))
        self.store.save_script(script["filename"], script["raw_text"], script["episodes"], words, script_id)
        return self.get_script(script_id)

    @staticmethod
    def _hotwords(words: Any) -> list[str]:
        if not isinstance(words, list) or any(not isinstance(word, str) or len(word) > 100 for word in words):
            raise KitError(422, "INVALID_HOTWORDS", "热词须是字符串，每个热词最多 100 字。")
        return list(dict.fromkeys(word.strip() for word in words if word.strip()))[:300]

    def _llm_settings(self, payload: dict[str, Any] | None) -> LLMSettings:
        if not payload:
            return self.cfg.llm
        try:
            settings = LLMSettings(**{**self.cfg.llm.__dict__, **payload, "enabled": True})
            url = urlsplit(settings.base_url)
            if url.scheme not in {"https", "http"} or not url.hostname or url.username or url.password:
                raise ValueError("请填写有效的 OpenAI 兼容 HTTP(S) 地址。")
            if not isinstance(settings.model, str) or not settings.model.strip():
                raise ValueError("请填写模型名。")
            if not isinstance(settings.api_key, str) or not 1 <= float(settings.timeout_sec) <= 120:
                raise ValueError("请填写有效的鉴权及 1 至 120 秒请求超时。")
            settings.timeout_sec = float(settings.timeout_sec)
            return settings
        except (TypeError, ValueError) as exc:
            raise KitError(422, "INVALID_LLM", str(exc)) from exc

    def test_llm(self, payload: dict[str, Any]) -> dict[str, Any]:
        import httpx

        settings = self._llm_settings(payload.get("llm", payload))
        base = settings.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        try:
            response = httpx.post(url, json={
                "model": settings.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 8,
            }, headers=headers, timeout=min(20.0, settings.timeout_sec))
            response.raise_for_status()
            if not response.json().get("choices"):
                raise ValueError("接口未返回 chat/completions 结果")
        except (httpx.HTTPError, ValueError) as exc:
            raise KitError(502, "LLM_TEST_FAILED", "测试连接失败，请检查接口地址、模型和鉴权。") from exc
        return {"ok": True, "model": settings.model}

    def submit(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        from .core.script_parser import match_script_episodes

        if kind not in _KINDS:
            raise KitError(422, "INVALID_JOB", "请选择字幕、尾帧或一条龙。")
        chosen = payload.get("timelines")
        if not isinstance(chosen, list) or not chosen or len(chosen) > 250:
            raise KitError(422, "MISSING_TIMELINES", "请选择 1 至 250 条时间线。")
        mode = payload.get("commit_mode") or (
            "review" if kind == "endframe" and payload.get("preview_only") is not False else "auto_clean"
        )
        if mode not in _MODES:
            raise KitError(422, "INVALID_COMMIT_MODE", "选择的写回流程无效。")
        conflict = payload.get("overwrite_policy") or "refuse"
        if conflict not in _CONFLICTS:
            raise KitError(422, "INVALID_CONFLICT_POLICY", "选择的重名归档方式无效。")
        if kind == "endframe" and payload.get("preview_only") is True:
            mode = "review"
        timeline_set = self._submission_timelines(payload)
        timelines: list[dict[str, Any]] = []
        for identifier in chosen:
            value = str(identifier)
            hits = [tl for tl in timeline_set["timelines"] if tl["id"] == value]
            hits = hits or [tl for tl in timeline_set["timelines"] if tl["name"] == value]
            if len(hits) != 1:
                raise KitError(422, "INVALID_TIMELINE", f"无法唯一识别时间线「{value}」。")
            if hits[0] not in timelines:
                timelines.append(hits[0])
        base = self.get_profile(payload.get("profile_name") or _DEFAULT_PROFILE)
        profile = self._profile(payload.get("profile") or {}, base)
        tracks = payload.get("dialogue_tracks", payload.get("track_ids", profile.subtitle.dialogue_tracks))
        if not isinstance(tracks, list) or any(type(index) is not int or index < 1 for index in tracks):
            raise KitError(422, "INVALID_AUDIO_TRACKS", "对白轨须是正整数编号。")
        script_id = payload.get("script_id")
        script = self._script(script_id) if script_id else {"episodes": {}, "hotwords": []}
        custom_mapping = payload.get("script_mapping", payload.get("mapping", {}))
        if not isinstance(custom_mapping, dict):
            raise KitError(422, "INVALID_SCRIPT_MAPPING", "剧本配对须按时间线保存。")
        mapping = {**match_script_episodes(script["episodes"], timelines)}
        for key, value in custom_mapping.items():
            if value is None or value == "":
                mapping.pop(key, None)
            elif str(value) in script["episodes"]:
                mapping[key] = str(value)
            else:
                raise KitError(422, "INVALID_SCRIPT_MAPPING", f"剧本中找不到第 {value} 集。")
        use_llm = bool(payload.get("use_llm"))
        llm = self._llm_settings(payload.get("llm")) if use_llm else None
        if use_llm and not (llm and llm.enabled and llm.base_url and llm.model):
            raise KitError(422, "INVALID_LLM", "启用 LLM 校对前，请填写接口地址和模型。")
        params = {
            "project_id": timeline_set["project_id"], "project_name": timeline_set["project_name"],
            "profile": profile.to_dict(), "script_id": script_id, "script_mapping": mapping,
            "script_episodes": script["episodes"], "script_reference_version": SCRIPT_REFERENCE_VERSION,
            "script_speakers": script.get("speakers", {}),
            "hotwords": self._hotwords(payload.get("hotwords", script["hotwords"])),
            "dialogue_tracks": tracks, "vocal_separation": bool(payload.get("vocal_separation", profile.subtitle.vocal_separation)),
            "use_llm": use_llm, "overlay_media_pool_id": payload.get("overlay_media_pool_id"),
            "overwrite_policy": conflict,
        }
        with self._gate:
            if self._closing:
                raise KitError(503, "SERVICE_CLOSING", "服务正在退出。")
            blocked = self.check_submission(params['project_id'], [tl['id'] for tl in timelines])
            job_id = self.store.create_job(kind, mode, params)
            if llm is not None:
                self._llm_sessions[job_id] = llm
            keys: set[str] = set()
            scheduled = []
            for index, tl in enumerate(timelines, 1):
                key = str(tl.get("episode") or tl.get("episode_guess") or index)
                while key in keys:
                    key = f"{key}_{index}"
                keys.add(key)
                if lock := blocked.get(tl['id']):
                    self.store.upsert_episode(job_id, key, tl['id'], tl['name'], 'failed', fps=tl['fps'],
                                              error='未调度此集。' + lock['message'])
                    continue
                scheduled.append(key)
                self.store.upsert_episode(job_id, key, tl["id"], tl["name"], "queued", fps=tl["fps"])
            self._schedule(job_id, scheduled, "prepare", llm=llm)
            return self.get_job(job_id)

    def _job(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if job is None:
            raise KitError(404, "JOB_NOT_FOUND", "无法找到这个任务。")
        return job

    def _episode(self, job_id: str, ep_key: str) -> dict[str, Any]:
        for episode in self._job(job_id)["episodes"]:
            if episode["ep_key"] == str(ep_key):
                return episode
        raise KitError(404, "EPISODE_NOT_FOUND", "无法找到任务中的这一集。")

    def save_unconfirmed_locks(self) -> list[dict[str, Any]]:
        try:
            locks = self.store.save_unconfirmed_locks()
            if not isinstance(locks, list):
                raise ValueError('缺少待确认记录列表')
            return locks
        except (sqlite3.Error, ValueError) as exc:
            raise KitError(409, 'SAVE_LOCKS_UNAVAILABLE', '无法核实保存待确认记录，请检查任务库后刷新。') from exc

    @staticmethod
    def _write_lock(locks, project_id, source, *targets):
        if not all(isinstance(value, str) and value.strip() for value in (project_id, source)):
            raise KitError(409, 'MISSING_IDENTITY', '缺少工程或源时间线标识，无法核实写入安全。')
        ids = {source, *(uid for uid in targets if uid)}
        return next((lock for lock in locks if lock['project_id'] == project_id and
                     (lock['source_timeline_id'] in ids or lock['timeline_id'] in ids
                      or not ids.isdisjoint(lock.get('related_timeline_ids', ())))), None)

    @classmethod
    def _episode_lock(cls, locks, project_id, episode, owned=None):
        result, plan = episode['result'], episode['plan']
        return cls._write_lock(locks, project_id, episode['timeline_id'], owned,
                               (result.get('subtitle') or {}).get('timeline_id'),
                               (result.get('endframe') or {}).get('timeline_id'),
                               (plan.get('endframe') or {}).get('timeline_id'), plan.get('previous_endframe_id'))

    def check_submission(self, project_id, selected):
        locks = self.save_unconfirmed_locks()
        blocked = {uid: lock for uid in selected if (lock := self._write_lock(locks, project_id, uid))}
        if blocked and len(blocked) == len(set(selected)):
            raise KitError(409, 'SAVE_UNCONFIRMED', next(iter(blocked.values()))['message'])
        return blocked

    def acknowledge_save(self, payload: dict[str, Any]) -> dict[str, Any]:
        fields = KitStore.SAVE_IDENTITY
        if (not isinstance(payload, dict) or payload.get('confirmed') is not True
                or payload.get('stage') not in ('subtitle', 'endframe')
                or any(not isinstance(payload.get(k), str) or not payload[k].strip() for k in fields)):
            raise KitError(422, 'INVALID_ACK', '请回原工程核对源时间线、目标时间线及保存状态，再明确确认。')
        identity = {field: payload[field] for field in fields}

        def check_project():
            if self.bridge.current_project_id() != identity['project_id']:
                raise KitError(409, 'PROJECT_CHANGED', '请回到任务原工程核对后再确认。')

        with self._gate:
            if self._closing or self._active:
                raise KitError(409, 'JOB_RUNNING', '请等当前工作区任务结束再核对。')
            check_project()
            if not self.store.acknowledge_save(identity, check_project):
                raise KitError(409, 'STALE_ACK', '记录已变化、不能唯一匹配或工作区正忙，请刷新后重新核对。')
            return self.get_job(identity['job_id'])

    def get_job(self, job_id: str) -> dict[str, Any]:
        job = self._job(job_id)
        params = job.pop("params")
        job['project_id'] = params.get('project_id')
        locks = job['save_unconfirmed_locks'] = self.save_unconfirmed_locks()
        job["project_name"] = params.get("project_name")
        job["profile_name"] = params.get("profile", {}).get("name")
        for episode in job["episodes"]:
            plan = episode["plan"]
            prepared = plan.get("subtitle", {})
            if prepared and self._has_legacy_script_reference(params):
                cues = self.store.get_cues(job_id, episode["ep_key"])
                self._refresh_script_audit(episode, params, cues)
            tail = {} if plan.get("endframe_source_changed") else plan.get("endframe", {})
            public_tail = {key: tail[key] for key in (
                "final_name", "freeze_start", "freeze_duration", "overlay_start", "common_end",
                "pre_roll", "frame_offset", "warnings", "bgm_clips", "fps",
            ) if key in tail}
            if public_tail:
                public_tail["frame_probe"] = {
                    key: value for key, value in tail.get("frame_probe", {}).items() if key != "thumbnail_path"
                }
                public_tail["thumbnail_ready"] = bool(tail.get("frame_probe", {}).get("thumbnail_path"))
            locked = not job['project_id'] or bool(self._episode_lock(locks, job['project_id'], episode))
            episode.update(self._subtitle_status(episode, locked=locked))
            episode['can_retry_endframe'] = not locked and self._can_retry_endframe(job['kind'], episode)
            episode["plan"] = {
                "subtitle": {key: prepared[key] for key in ("timeline", "warnings", "script_review") if key in prepared},
                "endframe": public_tail,
            }
        return job

    def list_jobs(self, limit: int = 30) -> dict[str, Any]:
        return {"jobs": self.store.list_jobs(max(1, min(int(limit), 100))),
                "save_unconfirmed_locks": self.save_unconfirmed_locks()}

    def delete_jobs(self, job_ids: list[str]) -> dict[str, Any]:
        if not isinstance(job_ids, list) or not 1 <= len(job_ids) <= 100 or any(
            not isinstance(job_id, str) or not 1 <= len(job_id) <= 128 for job_id in job_ids
        ):
            raise KitError(422, "INVALID_JOB_SELECTION", "请选择 1 至 100 个有效任务。")
        ids = list(dict.fromkeys(job_ids))
        with self._gate:
            blocked = [job_id for job_id in ids if job_id in self._active]
            if not blocked:
                deleted, blocked = self.store.delete_jobs(ids, _ACTIVE)
            if blocked:
                raise KitError(409, "JOB_PROTECTED", "任务正在处理或含保存核对证据，不能删除。", {"job_ids": blocked})
            for job_id in deleted:
                self._llm_sessions.pop(job_id, None)
        return {"deleted_job_ids": deleted}

    def list_events(self, job_id: str, after: int = 0) -> list[dict[str, Any]]:
        self._job(job_id)
        return self.store.list_events(job_id, max(int(after), 0))

    def _event(self, job_id: str, event_type: str, **event: Any) -> None:
        self.store.append_event(job_id, {"type": event_type, "job_id": job_id, **event})

    def _set_status(self, job_id: str, status: str, *, summary: dict[str, Any] | None = None) -> None:
        self.store.update_job(job_id, status=status, summary=summary)
        self._event(job_id, "job", status=status, summary=summary)

    def _set_episode(
        self, job_id: str, episode: dict[str, Any], status: str, *,
        cues: list[dict[str, Any]] | None = None, published: tuple[str, str] | None = None, **changes: Any,
    ) -> None:
        episode.update(status=status, error=None)
        episode.update(changes)
        if published is not None:
            project_id, kind = published
            result = episode["result"][kind]
            output = (project_id, kind, result["timeline_name"], result["timeline_id"])
            episode["_publication"] = (output, cues)
        output, published_cues = episode.get("_publication", (None, None))
        self.store.upsert_episode(
            job_id, episode["ep_key"], episode["timeline_id"], episode["timeline_name"],
            episode["status"], fps=episode.get("fps"), plan=episode["plan"], audit=episode["audit"],
            result=episode["result"], error=episode.get("error"),
            cues=cues if cues is not None else published_cues, output=output,
        )
        episode.pop("_publication", None)
        if published is not None and result.get("restore_warning"):
            # The durable warning lives on result.subtitle / result.endframe
            # above. Failure to post this transient hint must not invite a retry.
            try:
                self._event(job_id, "progress", ep_key=episode["ep_key"], stage="restore_warning",
                            message=result["restore_warning"])
            except (OSError, sqlite3.Error):
                pass
        self._event(
            job_id, "episode", ep_key=episode["ep_key"], timeline_name=episode["timeline_name"],
            status=status, error=episode.get("error"),
        )

    def _workdir(self, job_id: str, episode: dict[str, Any]) -> Path:
        return self._data_path(Path("jobs") / job_id / episode["ep_key"])

    def _data_path(self, path: str | Path) -> Path:
        resolved = (self.data_dir / path).resolve()
        if not resolved.is_relative_to(self.data_dir):
            raise KitError(422, "INVALID_ASSET", "任务附件路径位于工作目录之外。")
        return resolved

    def _asset_ref(self, path: str | Path) -> str:
        return str(self._data_path(path).relative_to(self.data_dir))

    def _prepared(self, episode: dict[str, Any]) -> dict[str, Any]:
        prepared = dict(episode["plan"].get("subtitle", {}))
        if not prepared:
            raise KitError(409, "SUBTITLE_NOT_READY", "这一集尚未生成字幕草稿。")
        for key in ("audio_path", "waveform_path", "cache_path"):
            if prepared.get(key):
                prepared[key] = str(self._data_path(prepared[key]))
        return prepared

    @staticmethod
    def _subtitle_status(episode: dict[str, Any], *, locked: bool = False) -> dict[str, Any]:
        plan, audit = episode["plan"], episode["audit"]
        writeback = plan.get("subtitle_writeback", {})
        editable = (not locked and bool(plan.get("subtitle")) and episode["status"] in {"review", "completed"}
                    and not episode["result"].get("save_unconfirmed") and not episode['result'].get('save_acknowledged'))
        pending = writeback.get("pending_changes", False)
        blocked = writeback.get("blocked_error_cues", 0)
        writable = 0 if blocked else writeback.get("writable_cues")
        return {
            "can_edit_subtitle": editable,
            "can_commit_subtitle": editable and writable != 0 and (pending or not episode["result"].get("subtitle")),
            "subtitle_review_pending": bool(blocked or pending or audit.get("error_count") or audit.get("warn_count")),
            "subtitle_writeback": {
                "writable_cues": writable,
                "skipped_error_cues": writeback.get("skipped_error_cues"),
                **({"blocked_error_cues": blocked} if blocked else {}),
                "pending_changes": pending,
            },
        }

    @staticmethod
    def _cue_row(cue: dict[str, Any]) -> tuple[int, int, str]:
        return cue["start_frame"], cue["end_frame"], cue["text"]

    @classmethod
    def _update_subtitle_writeback(
        cls, episode: dict[str, Any], cues: list[dict[str, Any]], *, incomplete: int = 0,
    ) -> str | None:
        writeback = episode["plan"].setdefault("subtitle_writeback", {})
        timeline = episode["plan"].get("subtitle", {}).get("timeline", {})
        blocked = incomplete
        if timeline.get("require_complete_subtitles"):
            blocked = max(blocked, sum(
                cue.get("source") in _GENERATED_CUE_SOURCES and subtitle_has_error(cue) for cue in cues
            ))
        rows = [list(cls._cue_row(cue)) for cue in cues if not subtitle_has_error(cue)]
        writeback.update(
            writable_cues=0 if blocked else len(rows),
            skipped_error_cues=0 if blocked else len(cues) - len(rows),
            pending_changes="published_rows" in writeback and (bool(blocked) or rows != writeback["published_rows"]),
        )
        if blocked:
            writeback["blocked_error_cues"] = blocked
            return f"有 {blocked} 条自动字幕存在错误。为避免漏字，已暂停整集写回，请在字幕审校中修正后再写回。"
        writeback.pop("blocked_error_cues", None)
        return None

    def get_cues(self, job_id: str, ep_key: str, flagged_only: bool = False) -> dict[str, Any]:
        with self._gate:
            episode = self._episode(job_id, ep_key)
            timeline = self._prepared(episode)["timeline"]
            params = self._job(job_id)["params"]
            subtitle = self._profile(params["profile"]).subtitle
            refresh = self._has_legacy_script_reference(params)
            cues = self.store.get_cues(job_id, ep_key, flagged_only=flagged_only and not refresh)
            if refresh:
                self._refresh_script_audit(episode, params, cues)
                if flagged_only:
                    cues = [cue for cue in cues if cue["flags"]]
            published = episode["plan"].get("subtitle_writeback", {}).get("published_rows")
            old_output = published is None and bool(episode["result"].get("subtitle"))
            written = {tuple(row) for row in published or []}
            for cue in cues:
                if old_output or self._cue_row(cue) in written:
                    cue["writeback_status"] = "written"
                else:
                    cue["writeback_status"] = "skipped_error" if subtitle_has_error(cue) else "pending"
            locked = bool(self._episode_lock(self.save_unconfirmed_locks(), params['project_id'], episode))
            return {
                "job_id": job_id, "ep_key": str(ep_key), "fps": episode["fps"],
                "start_frame": 0, "end_frame": timeline["end_frame"] - timeline["start_frame"],
                "timeline_start_frame": timeline["start_frame"], "revision": episode["updated_at"],
                "rules": {
                    "max_visual_chars": subtitle.max_visual_chars,
                    "min_frames": subtitle.min_frames,
                    "gap_snap_sec": subtitle.gap_snap_sec,
                },
                "hotwords": params.get("hotwords", []),
                "cues": cues, "audit": episode["audit"], **self._subtitle_status(episode, locked=locked),
            }

    def _refresh_script_audit(self, episode: dict, params: dict, cues: list[dict]) -> None:
        episode["audit"] = refresh_script_references(
            cues, episode["audit"], self._episode_script(params, episode), params.get("hotwords", []),
        )

    @staticmethod
    def _has_legacy_script_reference(params: dict[str, Any]) -> bool:
        return bool(params.get("script_id") or params.get("script_episodes")) and (
            params.get("script_reference_version") != SCRIPT_REFERENCE_VERSION
        )

    def _episode_script(self, params: dict[str, Any], episode: dict[str, Any]) -> list[str]:
        mapping = params.get("script_mapping", {})
        key = mapping.get(episode["timeline_id"], mapping.get(episode["timeline_name"]))
        if key is None:
            return []
        episodes = params.get("script_episodes", {})
        # Version 2 already saved clean dialogue per episode. Updating a diagnostic
        # must use that job's snapshot, even if the uploaded script is no longer there.
        version = params.get("script_reference_version")
        has_dialogue_snapshot = isinstance(version, int) and version >= 2 and str(key) in episodes
        if self._has_legacy_script_reference(params) and not has_dialogue_snapshot:
            script = self._saved_script(params["script_id"]) if params.get("script_id") else None
            episodes = script["episodes"] if script and script["raw_text"] else {}
        if "script_speakers" not in params:
            return episodes.get(str(key), [])
        review = episode.get("plan", {}).get("subtitle", {}).get("script_review", {})
        return episode_lines(
            episodes, key, params["script_speakers"], params.get("hotwords", ()),
            selection=review.get("neighbor_lines"),
        )

    def patch_cues(self, job_id: str, ep_key: str, payload: dict[str, Any]) -> dict[str, Any]:
        edits = payload.get("edits", payload.get("cues", payload.get("updates", [])))
        insertions = payload.get("insertions", [])
        deletions = payload.get("deletions", [])
        if not (edits or insertions or deletions) or any(
            not isinstance(items, list) or any(type(item) is not kind for item in items)
            for items, kind in ((edits, dict), (insertions, dict), (deletions, int))
        ):
            raise KitError(422, "INVALID_CUE_EDIT", "请提交至少一条有效的字幕修改、新增或删除操作。")
        with self._gate:
            job = self._job(job_id)
            episode = self._episode(job_id, ep_key)
            self._require_idle(job)
            self._require_write_allowed(job['params']['project_id'], episode)
            if not self._subtitle_status(episode)["can_edit_subtitle"]:
                raise KitError(409, "SUBTITLE_NOT_EDITABLE", "当前字幕结果不可编辑。")
            revision = payload.get("revision")
            if revision is not None and revision != episode["updated_at"]:
                raise KitError(409, "STALE_CUE_REVISION", "字幕已更新，请重新载入后再修改。")
            original = self.store.get_cues(job_id, ep_key)
            writeback = episode["plan"].setdefault("subtitle_writeback", {})
            was_blocked = bool(writeback.get("blocked_error_cues"))
            if episode["result"].get("subtitle") and "published_rows" not in writeback:
                # Older versions wrote the complete draft and locked it against further edits.
                writeback["published_rows"] = [list(self._cue_row(cue)) for cue in original]
            try:
                updated = self.subtitles.update_cues(
                    self._prepared(episode), original, edits,
                    insertions=insertions, deletions=deletions,
                    realign=bool(payload.get("realign")), profile=self._profile(job["params"]["profile"]),
                    script_lines=self._episode_script(job["params"], episode),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise KitError(422, "INVALID_CUE_EDIT", str(exc)) from exc
            if "review_state" in updated:
                episode["plan"]["subtitle"]["review_state"] = updated["review_state"]
            blocked = self._update_subtitle_writeback(episode, updated["cues"])
            status = "review" if blocked else episode["status"]
            if (was_blocked and not blocked and not writeback["pending_changes"] and episode["result"].get("subtitle")
                    and (job["kind"] == "subtitles" or episode["result"].get("endframe"))):
                status = "completed"
            self._set_episode(
                job_id, episode, status, error=blocked,
                cues=updated["cues"], audit=updated["audit"],
            )
            self._settle(job_id)
            response = self.get_cues(job_id, ep_key)
            if "cue_index_map" in updated:
                response["cue_index_map"] = updated["cue_index_map"]
            return response

    def get_audio(self, job_id: str, ep_key: str, start_frame: int | None = None, seconds: float = 3) -> bytes:
        from .core.pipeline_subtitles import wav_slice

        episode = self._episode(job_id, ep_key)
        prepared = self._prepared(episode)
        path = Path(prepared["audio_path"])
        if not path.is_file():
            raise KitError(404, "AUDIO_UNAVAILABLE", "这一集的审校音频已不可用。")
        return wav_slice(path, max(0, start_frame or 0) / episode["fps"], min(max(float(seconds), 0.1), 15.0))

    def get_waveform(
        self, job_id: str, ep_key: str, start_frame: int | None = None, end_frame: int | None = None,
    ) -> dict[str, Any]:
        episode = self._episode(job_id, ep_key)
        path = Path(self._prepared(episode)["waveform_path"])
        if not path.is_file():
            raise KitError(404, "WAVEFORM_UNAVAILABLE", "这一集的审校波形已不可用。")
        waveform = json.loads(path.read_text(encoding="utf-8"))
        step = waveform["step_ms"]
        fps = episode["fps"]
        first = max(0, math.floor((start_frame or 0) * 1000 / fps / step))
        last = min(len(waveform["speech_db"]), math.ceil(end_frame * 1000 / fps / step)) if end_frame is not None else len(waveform["speech_db"])
        return {
            "fps": fps, "step_ms": step, "start_ms": first * step,
            "start_frame": start_frame or 0, "end_frame": end_frame or round(last * step * fps / 1000),
            "samples": waveform["speech_db"][first:last],
            "full_db": waveform.get("full_db", [])[first:last],
            "speech_islands": [island for island in waveform.get("speech_islands", [])
                               if island["end_sec"] >= first * step / 1000 and island["start_sec"] <= last * step / 1000],
        }

    def get_thumb(self, job_id: str, ep_key: str) -> Path:
        episode = self._episode(job_id, ep_key)
        plan = episode["plan"]
        thumb = None if plan.get("endframe_source_changed") else plan.get("endframe", {}).get("frame_probe", {}).get("thumbnail_path")
        if not thumb or not self._data_path(thumb).is_file():
            raise KitError(404, "THUMBNAIL_UNAVAILABLE", "这一集还没有可用的定格底片缩略图。")
        return self._data_path(thumb)

    def adjust_endframe(self, job_id: str, ep_key: str, offset_frames: int) -> dict[str, Any]:
        if type(offset_frames) is not int or not -12 <= offset_frames <= 12:
            raise KitError(422, "INVALID_OFFSET", "请输入 0 至 12 帧的前移量。")
        with self._gate:
            job = self._job(job_id)
            episode = self._episode(job_id, ep_key)
            self._require_idle(job)
            self._require_write_allowed(job['params']['project_id'], episode)
            if episode["status"] != "review" or not episode["plan"].get("endframe"):
                raise KitError(409, "ENDFRAME_NOT_EDITABLE", "这一集的尾帧预览尚不可调整。")
            try:
                self._make_endframe(job, episode, abs(offset_frames), status="review")
            except ValueError as exc:
                raise KitError(422, "INVALID_ENDFRAME_OFFSET", str(exc)) from exc
            except (ResolveConnectionError, OSError) as exc:
                episode["plan"]["endframe_failure"] = True
                self._set_episode(job_id, episode, "review", error=str(exc))
                raise KitError(409, "ENDFRAME_CAPTURE_FAILED", str(exc)) from exc
            return self.get_job(job_id)

    def _require_write_allowed(self, project_id: str, episode: dict[str, Any], owned=None) -> None:
        if episode['result'].get('save_acknowledged'):
            raise KitError(409, 'SAVE_ACKNOWLEDGED', '该集已由用户核对并终止，不能续写。')
        pending = episode['result'].get('save_unconfirmed') or self._episode_lock(
            self.save_unconfirmed_locks(), project_id, episode, owned)
        if pending:
            raise KitError(409, 'SAVE_UNCONFIRMED', pending['message'])

    def _require_idle(self, job: dict[str, Any]) -> None:
        if job["job_id"] in self._active or job["status"] in _ACTIVE:
            raise KitError(409, "JOB_RUNNING", "这项任务尚在处理，请等待当前步骤结束。")

    def commit_job(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._gate:
            job = self._job(job_id)
            self._require_idle(job)
            stage = payload.get("stage")
            if stage not in (None, "subtitle", "endframe"):
                raise KitError(422, "INVALID_COMMIT_STAGE", "请选择写回字幕或尾帧。")

            locks = self.save_unconfirmed_locks()
            project_id = job['params']['project_id']

            def available(ep):
                return not (ep['result'].get('save_acknowledged') or self._episode_lock(locks, project_id, ep))

            def can_commit(ep: dict[str, Any]) -> bool:
                if not available(ep) or ep["plan"].get("subtitle_writeback", {}).get("blocked_error_cues"):
                    return False
                subtitles = job["kind"] != "endframe" and self._subtitle_status(ep)["can_commit_subtitle"]
                tail = job["kind"] != "subtitles" and ep["status"] == "review" and not ep["result"].get("endframe") and (
                    ep["plan"].get("endframe") or (job["kind"] == "pipeline" and ep["result"].get("subtitle"))
                )
                return (stage != "endframe" and subtitles) or (stage != "subtitle" and bool(tail))

            keys = payload.get("episodes")
            if keys is None:
                keys = [ep["ep_key"] for ep in job["episodes"] if can_commit(ep)]
            if not isinstance(keys, list):
                raise KitError(422, "INVALID_EPISODES", "请提交要写回的集数。")
            if not keys:
                if job["status"] == "completed":
                    return self.get_job(job_id)
                raise KitError(409, "NOTHING_TO_COMMIT", "当前没有等待写回的集数。")
            selected = [self._episode(job_id, str(key)) for key in dict.fromkeys(keys)]
            episodes = [episode for episode in selected if available(episode)]
            if not episodes:
                self._require_write_allowed(project_id, selected[0])
                raise KitError(409, 'STALE_SAVE_LOCKS', '待确认状态已变化，请刷新后再提交。')
            if any(ep["status"] not in {"review", "completed"} for ep in episodes):
                raise KitError(409, "NOTHING_TO_COMMIT", "所选集数中有草稿尚未准备好。")
            conflict = payload.get("overwrite_policy")
            if conflict is not None and conflict not in _CONFLICTS:
                raise KitError(422, "INVALID_CONFLICT_POLICY", "选择的重名归档方式无效。")
            chosen = [ep["ep_key"] for ep in episodes if can_commit(ep)]
            if chosen:
                self._schedule(
                    job_id, chosen, "commit", force=bool(payload.get("force")), conflict=conflict, stage=stage,
                    continue_endframe=bool(payload.get("continue_endframe")),
                )
            elif any(ep["status"] == "review" for ep in episodes):
                raise KitError(409, "NOTHING_TO_COMMIT", "所选集数没有可写回的字幕或尾帧。")
            return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._gate:
            self._job(job_id)
            event = self._active.get(job_id)
            if not event:
                raise KitError(409, "JOB_NOT_RUNNING", "这项任务当前没有运行中的步骤。")
            event.set()
            self._event(job_id, "progress", stage="cancelling", message="会在当前安全步骤结束后取消。")
            return self.get_job(job_id)

    @staticmethod
    def _can_retry_endframe(kind: str, episode: dict[str, Any]) -> bool:
        if (episode["result"].get("save_unconfirmed") or episode['result'].get('save_acknowledged')
                or episode["result"].get("endframe")
                or episode["status"] not in {"review", "failed", "cancelled"}):
            return False
        if kind != "endframe" and not (kind == "pipeline" and episode["result"].get("subtitle")):
            return False
        plan = episode["plan"]
        if plan.get("subtitle_writeback", {}).get("blocked_error_cues"):
            return False
        return bool(episode["status"] in {"failed", "cancelled"} or plan.get("endframe_failure")
                    or plan.get("endframe_source_changed")
                    or (episode.get("error") and not plan.get("endframe")
                        and not plan.get("subtitle_writeback", {}).get("pending_changes")))

    def retry_episode(self, job_id: str, ep_key: str) -> dict[str, Any]:
        with self._gate:
            job = self._job(job_id)
            episode = self._episode(job_id, ep_key)
            self._require_idle(job)
            self._require_write_allowed(job['params']['project_id'], episode)
            if self._can_retry_endframe(job["kind"], episode):
                self._set_episode(job_id, episode, "queued")
                self._schedule(job_id, [episode["ep_key"]], "retry_endframe", continue_endframe=True)
                return self.get_job(job_id)
            if episode["status"] not in {"failed", "cancelled"}:
                raise KitError(409, "EPISODE_NOT_RETRYABLE", "请选择失败或已取消的集数。")
            llm = self._llm_sessions.get(job_id) or (self.cfg.llm if self.cfg.llm.enabled else None)
            if job["params"].get("use_llm") and llm is None:
                raise KitError(409, "LLM_SETTINGS_REQUIRED", "请重新发起任务，临时的 LLM 配置已结束。")
            self._set_episode(job_id, episode, "queued")
            self._schedule(job_id, [episode["ep_key"]], "prepare",
                           llm=llm if job["params"].get("use_llm") else None)
            return self.get_job(job_id)

    def _schedule(
        self, job_id: str, episodes: list[str], task: str, *,
        llm: LLMSettings | None = None, force: bool = False, conflict: str | None = None,
        continue_endframe: bool = False, stage: str | None = None,
    ) -> None:
        if self._closing:
            raise KitError(503, "SERVICE_CLOSING", "服务正在退出。")
        event = threading.Event()
        self._active[job_id] = event
        self._set_status(job_id, "queued" if task == "prepare" else "committing")
        self._worker.submit(self._run, job_id, set(episodes), task, event, llm, force, conflict, continue_endframe, stage)

    @staticmethod
    def _checkpoint(cancel: threading.Event) -> None:
        if cancel.is_set():
            raise _Cancelled()

    def _run(
        self, job_id: str, selected: set[str], task: str, cancel: threading.Event,
        llm: LLMSettings | None, force: bool, conflict: str | None, continue_endframe: bool, stage: str | None,
    ) -> None:
        try:
            job = self._job(job_id)
            self._set_status(job_id, "running" if task == "prepare" else "committing")
            seen = set()
            for episode in job["episodes"]:
                if (episode["ep_key"] not in selected or episode["result"].get("save_unconfirmed")
                        or episode['result'].get('save_acknowledged')):
                    continue
                started = time.perf_counter()
                try:
                    self._checkpoint(cancel)
                    self._require_write_allowed(job['params']['project_id'], episode)
                    if episode['timeline_id'] in seen:
                        raise KitError(409, 'DUPLICATE_SOURCE', '本批已处理相同源时间线，已跳过重复项。')
                    seen.add(episode['timeline_id'])
                    if self.bridge.current_project_id() != job["params"]["project_id"]:
                        raise ResolveConnectionError("请打开发起任务时使用的 Resolve 工程后再继续。")
                    if task == "prepare":
                        self._prepare_episode(job, episode, cancel, llm)
                        blocked = episode["plan"].get("subtitle_writeback", {}).get("blocked_error_cues")
                        if job["commit_mode"] == "review" or blocked:
                            continue
                    self._checkpoint(cancel)
                    self._commit_episode(
                        job, episode, force or job["commit_mode"] == "auto_all", conflict,
                        cancel, task == "prepare" or continue_endframe,
                        stage="endframe" if task == "retry_endframe" else stage, retry_endframe=task == "retry_endframe",
                    )
                except _Cancelled:
                    if not episode["plan"] and not episode["result"]:
                        target = self._workdir(job_id, episode)
                        if target.is_dir():
                            shutil.rmtree(target)
                        self._set_episode(job_id, episode, "cancelled")
                    else:
                        self._set_episode(job_id, episode, "review", error="待写回步骤已取消。")
                except Exception as exc:
                    subtitle_written = episode["result"].get("subtitle")
                    prepared = subtitle_written or episode["plan"].get("subtitle") or episode["plan"].get("endframe")
                    self._set_episode(job_id, episode, "review" if prepared else "failed", error=str(exc))
                finally:
                    seconds = round(time.perf_counter() - started, 2)
                    self._event(job_id, "progress", ep_key=episode["ep_key"], stage="episode_settled", elapsed_seconds=seconds)
        finally:
            with self._gate:
                self._settle(job_id)
                self._active.pop(job_id, None)

    def _settle(self, job_id: str) -> None:
        state, report = KitStore.job_outcome(self.store.get_episodes(job_id))
        if state == 'completed':
            self._llm_sessions.pop(job_id, None)
        self._set_status(job_id, state, summary=report)

    def _prepare_episode(
        self, job: dict[str, Any], episode: dict[str, Any], cancel: threading.Event,
        llm: LLMSettings | None,
    ) -> None:
        params, job_id = job["params"], job["job_id"]
        self._set_episode(job_id, episode, "preparing")
        if job["kind"] == "endframe":
            self._make_endframe(job, episode, status="review")
            return

        def progress(stage: str, message: str) -> None:
            self._checkpoint(cancel)
            self._event(job_id, "progress", ep_key=episode["ep_key"], stage=stage, message=message)

        options = {
            "dialogue_tracks": params["dialogue_tracks"] or None,
            "vocal_separation": params["vocal_separation"], "use_llm": params["use_llm"],
            "llm": llm, "expected_project_id": params["project_id"],
        }
        lines = self._episode_script(params, episode)
        mapping = params.get("script_mapping", {})
        number = mapping.get(episode["timeline_id"], mapping.get(episode["timeline_name"]))
        if number is not None and not lines:
            raise ValueError(f"剧本第 {number} 集没有可用对白，请核对集数或明确选择「仅听写」。")
        prepared = self.subtitles.prepare(
            episode["timeline_id"], self._workdir(job_id, episode),
            profile=self._profile(params["profile"]), options=options,
            script_lines=lines, hotwords=params["hotwords"] if lines or not params.get("script_id") else [],
            progress=progress,
        )
        self._checkpoint(cancel)
        cues, audit = prepared.pop("cues"), prepared.pop("audit")
        chosen = getattr(lines, "resolved", None)
        prepared["script_review"] = {
            "episode": number, "lines": len(chosen if chosen is not None else lines),
            "preserved": sum(cue.get("source") == "manual" for cue in cues),
            "corrected": sum(f.get("code") == "SCRIPT_ADOPTED" for f in audit.get("flagged", [])),
        }
        if chosen is not None:
            prepared["script_review"]["neighbor_lines"] = list(chosen.selection)
        for key in ("audio_path", "waveform_path", "cache_path"):
            if prepared.get(key):
                prepared[key] = self._asset_ref(prepared[key])
        episode["plan"]["subtitle"] = prepared
        blocked = self._update_subtitle_writeback(episode, cues)
        self._set_episode(
            job_id, episode, "review", error=blocked, cues=cues, audit=audit, fps=prepared["timeline"]["fps"],
        )

    def _make_endframe(self, job: dict[str, Any], episode: dict[str, Any], offset: int = 0, *, status: str) -> None:
        params, job_id = job["params"], job["job_id"]
        profile = self._profile(params["profile"])
        workdir = self._workdir(job_id, episode)
        previous = episode["plan"].get("endframe", {})
        old_capture = previous.get("timeline_capture") or {}
        self._event(job_id, "progress", ep_key=episode["ep_key"], stage="endframe_preview", message="正在读取尾帧画面并检查黑场。")
        kwargs = {
            "frame_offset": offset, "thumb_dir": workdir,
            "overlay_media_pool_id": params.get("overlay_media_pool_id"),
        }
        with self.bridge.project_scope(params["project_id"]):
            if job["kind"] == "pipeline":
                plan = plan_subtitled_endframe(self.bridge, episode["result"]["subtitle"], profile.endframe, **kwargs)
            else:
                plan = plan_endframe(self.bridge, episode["timeline_id"], profile.endframe, **kwargs)
        if thumb := plan["frame_probe"].get("thumbnail_path"):
            plan["frame_probe"]["thumbnail_path"] = self._asset_ref(thumb)
        if capture := plan.get("timeline_capture"):
            capture["path"] = self._asset_ref(capture["path"])
        episode["plan"]["endframe"] = plan
        episode["plan"].pop("endframe_failure", None)
        episode["plan"].pop("endframe_source_changed", None)
        self._set_episode(job_id, episode, status)
        # A retimed clip has both a small UI preview and a full-size capture.
        # Never touch the published copy in the 定格素材 subfolder.
        keep = {self._data_path(ref) for ref in (
            plan["frame_probe"].get("thumbnail_path"), (plan.get("timeline_capture") or {}).get("path")
        ) if ref}
        for ref in {previous.get("frame_probe", {}).get("thumbnail_path"), old_capture.get("path")} - {None, ""}:
            try:
                path = self._data_path(ref)
                if path.parent != workdir or path in keep:
                    continue
                if re.fullmatch(r"ef_[0-9a-f]{32}\.jpg", path.name) or (
                    re.fullmatch(r"ef_still_[0-9a-f]{32}\.png", path.name) and ref == old_capture.get("path")
                    and path.is_file() and image_digest(path) == old_capture.get("sha256")
                ):
                    path.unlink(missing_ok=True)
            except (KitError, ResolveConnectionError, OSError) as exc:
                self._event(job_id, "progress", ep_key=episode["ep_key"], message=f"旧尾帧预览未能清理。{exc}")

    def _hold_for_confirmation(
        self, job_id: str, episode: dict[str, Any], kind: str, exc: SaveUnconfirmed,
        *, input_id: str | None = None,
    ) -> None:
        # One uncertain output, one acknowledgement. Keep the confirmed earlier
        # stage and guard the actual tail input even when it differs from the source.
        pending = {
            "stage": kind, "timeline_id": exc.timeline_id,
            "timeline_name": exc.timeline_name, "message": str(exc),
        }
        if input_id and input_id not in (episode['timeline_id'], exc.timeline_id):
            pending['related_timeline_ids'] = [input_id]
        episode['result']['save_unconfirmed'] = pending
        self._set_episode(job_id, episode, "review", error=str(exc))

    def _commit_episode(
        self, job: dict[str, Any], episode: dict[str, Any], force: bool,
        conflict: str | None, cancel: threading.Event, continue_endframe: bool,
        *, stage: str | None, retry_endframe: bool,
    ) -> None:
        job_id = job["job_id"]
        if episode["result"].get("save_unconfirmed") or episode['result'].get('save_acknowledged'):
            return
        self._require_write_allowed(job['params']['project_id'], episode)

        self._set_episode(job_id, episode, "committing")
        subtitle_published = False
        had_subtitle = bool(episode["result"].get("subtitle"))
        pending = episode["plan"].get("subtitle_writeback", {}).get("pending_changes")
        if job["kind"] != "endframe" and stage != "endframe" and (not had_subtitle or pending):
            try:
                subtitle_published = self._commit_subtitle(job, episode, conflict)
            except SaveUnconfirmed as exc:
                self._hold_for_confirmation(job_id, episode, "subtitle", exc)
                return
            if not subtitle_published:
                return
        if job["kind"] != "subtitles" and not episode["result"].get("endframe"):
            auto_first_write = stage == "subtitle" and not had_subtitle and job["commit_mode"] != "review"
            keep_going = continue_endframe or auto_first_write or bool(episode["plan"].get("previous_endframe_id"))
            try:
                self._commit_endframe(
                    job, episode, force, conflict, cancel,
                    pause_after_preview=subtitle_published and not keep_going, retry=retry_endframe,
                )
            except _Cancelled:
                raise
            except Exception:
                episode["plan"]["endframe_failure"] = True
                raise
            return
        self._set_episode(job_id, episode, "completed")

    def _commit_subtitle(self, job: dict[str, Any], episode: dict[str, Any], conflict: str | None) -> bool:
        job_id = job["job_id"]
        params = job["params"]
        project_id = params["project_id"]
        previous = episode["result"].get("subtitle")
        cues = self.store.get_cues(job_id, episode["ep_key"])
        result = {}
        if any(not subtitle_has_error(cue) for cue in cues):
            profile = self._profile(params["profile"])
            wanted = profile.subtitle.name_prefix + episode["timeline_name"]
            owned = previous["timeline_id"] if previous else self.store.owned_output(
                project_id, episode["timeline_id"], "subtitle", wanted
            )
            policy = conflict or ("archive_owned" if previous else params.get("overwrite_policy") or "refuse")
            self._event(job_id, "progress", ep_key=episode["ep_key"], stage="subtitle_commit", message="写入并回读可用字幕。")
            with self.bridge.project_scope(project_id):
                self._require_write_allowed(project_id, episode, owned)
                result = self.subtitles.commit(
                    self._prepared(episode), cues, profile=profile, owned_tl_id=owned,
                    conflict_policy=policy,
                    script_lines=self._episode_script(params, episode),
                )

        if (review_audit := result.pop("review_audit", None)) is not None:
            episode["audit"] = {**episode["audit"], **review_audit}
            indexed: dict[int, list[dict[str, Any]]] = {}
            for flag in review_audit["flagged"]:
                indexed.setdefault(flag["cue_idx"], []).append(flag)
            for index, cue in enumerate(cues):
                cue["flags"] = indexed.get(index, [])
        writeback = episode["plan"].setdefault("subtitle_writeback", {})
        if result.get("timeline_id"):
            skipped = set(result.get("skipped_cue_indices", []))
            writeback["published_rows"] = [list(self._cue_row(cue)) for index, cue in enumerate(cues) if index not in skipped]
        incomplete = 0
        if result.get("incomplete_subtitles"):
            incomplete = sum(
                cues[i].get("source") in _GENERATED_CUE_SOURCES for i in result.get("skipped_cue_indices", ())
            ) or 1
        blocked = self._update_subtitle_writeback(episode, cues, incomplete=incomplete)
        if not result.get("timeline_id"):
            message = blocked or "这一集没有可写回的字幕，请在字幕审校中修正后再写回。"
            if previous:
                message += "上次写回的版本仍可使用。"
            self._set_episode(job_id, episode, "review", error=message, cues=cues)
            return False

        episode["result"]["subtitle"] = result
        if old_tail := episode["result"].pop("endframe", None):
            episode["plan"]["previous_endframe_id"] = old_tail["timeline_id"]
        if old_tail or episode["plan"].get("endframe"):
            episode["plan"]["endframe_source_changed"] = True
        self._set_episode(job_id, episode, "committing", cues=cues, published=(project_id, "subtitle"))
        return True

    def _commit_endframe(
        self, job: dict[str, Any], episode: dict[str, Any], force: bool,
        conflict: str | None, cancel: threading.Event, *, pause_after_preview: bool, retry: bool,
    ) -> None:
        job_id = job["job_id"]
        project_id = job["params"]["project_id"]
        self._checkpoint(cancel)
        previous = episode["plan"].get("endframe", {})
        source_changed = episode["plan"].get("endframe_source_changed")
        if retry or not previous or source_changed:
            self._make_endframe(job, episode, previous.get("frame_offset", 0), status="committing")
        preview_only = retry and job["kind"] == "endframe" and job["commit_mode"] == "review" and not previous
        if pause_after_preview or preview_only:
            self._set_episode(job_id, episode, "review")
            return
        plan = episode["plan"]["endframe"]
        probe = plan["frame_probe"]
        if source_changed and job["commit_mode"] != "auto_all":
            force = False
        if (not probe.get("checked") or probe.get("black_frame_warning")) and not force:
            self._set_episode(job_id, episode, "review", error="尾帧底片需要确认，请检查预览后再写回。")
            return
        self._checkpoint(cancel)
        self._event(job_id, "progress", ep_key=episode["ep_key"], stage="endframe_commit", message="生成尾帧并验收。")
        owned = episode["plan"].get("previous_endframe_id")
        policy = conflict or ("archive_owned" if owned else job["params"].get("overwrite_policy") or "refuse")
        if not owned:
            owned = self.store.owned_output(project_id, episode["timeline_id"], "endframe", plan["final_name"])
        if capture := plan.get("timeline_capture"):
            plan = {**plan, "timeline_capture": {**capture, "path": str(self._data_path(capture["path"]))}}
        if plan.get('project_id', project_id) != project_id:
            raise KitError(409, 'PROJECT_CHANGED', '尾帧底片与任务不属于同一工程，请重新核对。')
        input_id = plan.get('timeline_id')
        try:
            with self.bridge.project_scope(project_id):
                self._require_write_allowed(project_id, episode, owned)
                result = execute_endframe(self.bridge, plan, conflict_policy=policy, owned_tl_id=owned)
        except SaveUnconfirmed as exc:
            self._hold_for_confirmation(job_id, episode, 'endframe', exc, input_id=input_id)
            return
        episode["result"]["endframe"] = result
        episode["plan"].pop("previous_endframe_id", None)
        episode["plan"].pop("endframe_failure", None)
        self._set_episode(job_id, episode, "completed", published=(project_id, "endframe"))
