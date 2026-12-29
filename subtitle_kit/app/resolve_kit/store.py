"""SQLite WAL state persistence for jobs, episodes, cues, scripts, and profiles."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .config import DATA_DIR, ProfileConfig


class KitStore:
    SAVE_IDENTITY = ('project_id', 'source_timeline_id', 'timeline_id', 'job_id', 'stage')

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or (DATA_DIR / "kit.sqlite")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    name TEXT PRIMARY KEY,
                    config_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scripts (
                    script_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    episodes_json TEXT NOT NULL,
                    hotwords_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    commit_mode TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episodes (
                    job_id TEXT NOT NULL,
                    ep_key TEXT NOT NULL,
                    timeline_id TEXT NOT NULL,
                    timeline_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    fps REAL,
                    plan_json TEXT NOT NULL,
                    audit_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    error TEXT,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (job_id, ep_key),
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS pending_saves ON episodes(job_id, ep_key)
                    WHERE json_type(result_json, '$.save_unconfirmed') IS NOT NULL;
                CREATE TABLE IF NOT EXISTS cues (
                    job_id TEXT NOT NULL,
                    ep_key TEXT NOT NULL,
                    cue_idx INTEGER NOT NULL,
                    start_frame INTEGER NOT NULL,
                    end_frame INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    flags_json TEXT NOT NULL,
                    confidence REAL,
                    PRIMARY KEY (job_id, ep_key, cue_idx),
                    FOREIGN KEY (job_id, ep_key) REFERENCES episodes(job_id, ep_key) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS job_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS job_events_cursor ON job_events(job_id,seq);
                CREATE TABLE IF NOT EXISTS outputs (
                    project_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    target_name TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    PRIMARY KEY(project_id, source_id, kind, target_name)
                );
                """
            )
            # Ensure default profile exists
            existing = conn.execute(
                "SELECT 1 FROM profiles WHERE name = ?", ("默认短剧模板",)
            ).fetchone()
            if not existing:
                default_prof = ProfileConfig()
                conn.execute(
                    "INSERT OR IGNORE INTO profiles (name, config_json, updated_at) VALUES (?, ?, ?)",
                    ("默认短剧模板", json.dumps(default_prof.to_dict(), ensure_ascii=False), time.time()),
                )

    # --- Profiles ---
    def save_profile(self, profile: ProfileConfig) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO profiles (name, config_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET config_json=excluded.config_json, updated_at=excluded.updated_at
                """,
                (profile.name, json.dumps(profile.to_dict(), ensure_ascii=False), time.time()),
            )

    def list_profiles(self) -> list[ProfileConfig]:
        with self._connect() as conn:
            rows = conn.execute("SELECT config_json FROM profiles ORDER BY updated_at DESC").fetchall()
        return [ProfileConfig.from_dict(json.loads(r["config_json"])) for r in rows]

    def get_profile(self, name: str) -> Optional[ProfileConfig]:
        with self._connect() as conn:
            row = conn.execute("SELECT config_json FROM profiles WHERE name = ?", (name,)).fetchone()
        return ProfileConfig.from_dict(json.loads(row["config_json"])) if row else None

    def delete_profile(self, name: str) -> bool:
        if name == "默认短剧模板":
            return False
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM profiles WHERE name = ?", (name,))
            return cur.rowcount > 0

    # --- Scripts ---
    def save_script(
        self,
        filename: str,
        raw_text: str,
        episodes: dict[str, Any],
        hotwords: list[str],
        script_id: Optional[str] = None,
    ) -> str:
        sid = script_id or uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scripts (script_id, filename, raw_text, episodes_json, hotwords_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(script_id) DO UPDATE SET
                    filename=excluded.filename, raw_text=excluded.raw_text,
                    episodes_json=excluded.episodes_json, hotwords_json=excluded.hotwords_json
                """,
                (
                    sid,
                    filename,
                    raw_text,
                    json.dumps(episodes, ensure_ascii=False),
                    json.dumps(hotwords, ensure_ascii=False),
                    time.time(),
                ),
            )
        return sid

    def get_script(self, script_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM scripts WHERE script_id = ?", (script_id,)).fetchone()
        if not row:
            return None
        return {
            "script_id": row["script_id"],
            "filename": row["filename"],
            "raw_text": row["raw_text"],
            "episodes": json.loads(row["episodes_json"]),
            "hotwords": json.loads(row["hotwords_json"]),
            "created_at": row["created_at"],
        }

    # --- Jobs & Episodes ---
    def create_job(
        self,
        kind: str,
        commit_mode: str = "review",
        params: Optional[dict[str, Any]] = None,
        job_id: Optional[str] = None,
    ) -> str:
        jid = job_id or f"job_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, kind, status, commit_mode, params_json, summary_json, error, created_at, updated_at)
                VALUES (?, ?, 'pending', ?, ?, '{}', NULL, ?, ?)
                """,
                (jid, kind, commit_mode, json.dumps(params or {}, ensure_ascii=False), now, now),
            )
        return jid

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        summary: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        sets = ["updated_at = ?"]
        vals: list[Any] = [time.time()]
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if summary is not None:
            sets.append("summary_json = ?")
            vals.append(json.dumps(summary, ensure_ascii=False))
        if error is not None or status is not None:
            sets.append("error = ?")
            vals.append(error)
        vals.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", vals)

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        return {
            "job_id": row["job_id"],
            "kind": row["kind"],
            "status": row["status"],
            "commit_mode": row["commit_mode"],
            "params": json.loads(row["params_json"]),
            "summary": json.loads(row["summary_json"]),
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "episodes": self.get_episodes(job_id),
        }

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, kind, status, commit_mode, summary_json, error, created_at, updated_at,
                       CASE WHEN json_valid(params_json) THEN json_extract(params_json, '$.project_id') END AS project_id,
                       CASE WHEN json_valid(params_json) THEN
                           CASE WHEN json_type(params_json, '$.project_name') = 'text'
                                THEN json_extract(params_json, '$.project_name') END
                       END AS project_name
                  FROM jobs ORDER BY created_at DESC LIMIT ?
                """, (limit,)
            ).fetchall()
        return [
            {
                "job_id": r["job_id"],
                "kind": r["kind"],
                "status": r["status"],
                "project_id": r["project_id"],
                "project_name": r["project_name"],
                "commit_mode": r["commit_mode"],
                "summary": json.loads(r["summary_json"]),
                "error": r["error"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    @staticmethod
    def _related_timeline_ids(row: sqlite3.Row, result: dict, lock: dict[str, str]) -> list[str]:
        pending = result['save_unconfirmed']
        related = pending.get('related_timeline_ids', [])
        if not isinstance(related, list) or not all(isinstance(uid, str) and uid.strip() for uid in related):
            raise ValueError('待确认保存记录中的关联时间线标识无效。')
        if not related and lock['stage'] == 'endframe':
            # Older jobs did not snapshot the writer input on the exception.
            # A current plan is direct evidence. In the combined pipeline only,
            # the verified subtitle output also identifies the tail source.
            plan = json.loads(row['plan_json'])
            tail = plan.get('endframe') or {}
            source = None
            if not plan.get('endframe_source_changed') and tail.get('project_id', lock['project_id']) == lock['project_id']:
                source = tail.get('timeline_id')
            if not source and row['kind'] == 'pipeline':
                subtitle = result.get('subtitle') or {}
                if subtitle.get('project_id', lock['project_id']) == lock['project_id']:
                    source = subtitle.get('timeline_id')
            if source:
                if not isinstance(source, str) or not source.strip():
                    raise ValueError('无法核对历史尾帧底片标识。')
                related = [source]
        return [uid for uid in dict.fromkeys(related) if uid not in (lock['source_timeline_id'], lock['timeline_id'])]

    @staticmethod
    def _pending_saves(conn: sqlite3.Connection):
        # The durable episode result is the sole authority, including pre-upgrade
        # jobs. Never derive protection from a page of recent jobs or UI state.
        # A validation traceback can retain a partially read cursor past conn.close().
        with closing(conn.execute("""
            SELECT e.job_id, e.ep_key, e.timeline_id, e.result_json, e.plan_json, j.kind,
                   json_extract(j.params_json, '$.project_id') AS project_id
              FROM episodes e JOIN jobs j ON j.job_id=e.job_id
             WHERE json_type(e.result_json, '$.save_unconfirmed') IS NOT NULL
             ORDER BY e.job_id, e.ep_key
        """)) as rows:
            for row in rows:
                result = json.loads(row['result_json'])
                pending = result['save_unconfirmed']
                if not isinstance(pending, dict) or pending.get('stage') not in ('subtitle', 'endframe'):
                    raise ValueError('待确认保存记录无效，不能确认写入安全。')
                lock = dict(project_id=row['project_id'], source_timeline_id=row['timeline_id'],
                            timeline_id=pending.get('timeline_id'), job_id=row['job_id'],
                            stage=pending['stage'], message=pending.get('message'))
                if not all(isinstance(v, str) and v.strip() for v in lock.values()):
                    raise ValueError('待确认保存记录缺少工程或时间线标识，请先核对任务库。')
                if related := KitStore._related_timeline_ids(row, result, lock):
                    lock['related_timeline_ids'] = related
                yield lock, row['ep_key'], result

    def save_unconfirmed_locks(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [lock for lock, _, _ in self._pending_saves(conn)]

    @staticmethod
    def job_outcome(episodes: list[dict]) -> tuple[str, dict]:
        counts = {s: sum(e['status'] == s for e in episodes) for s in ('completed', 'review', 'failed', 'cancelled')}
        state = ('review' if counts['review'] else 'failed' if counts['failed'] or not episodes
                 else 'cancelled' if counts['cancelled'] else 'completed')
        return state, {
            **counts, 'total': len(episodes),
            'error_count': sum(ep['audit'].get('error_count', 0) for ep in episodes),
            'warn_count': sum(ep['audit'].get('warn_count', 0) for ep in episodes),
        }

    def acknowledge_save(self, identity: dict[str, str], check_project: Callable[[], None]) -> bool:
        """Consume exactly one live identity and record the decision in the same transaction."""
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            matches = [(key, result) for lock, key, result in self._pending_saves(conn)
                       if {k: lock[k] for k in self.SAVE_IDENTITY} == identity]
            if len(matches) != 1 or conn.execute(
                "SELECT 1 FROM jobs WHERE status IN ('pending','queued','running','committing') LIMIT 1"
            ).fetchone():
                return False
            key, result = matches[0]
            job_id, now = identity['job_id'], time.time()
            result['save_acknowledged'] = {
                **identity, 'acknowledged_at': datetime.fromtimestamp(now, timezone.utc).isoformat(),
                'evidence': result.pop('save_unconfirmed'),
            }
            message = '已由用户人工核对，本集已终止，不再写入。'
            conn.execute("""UPDATE episodes SET status='cancelled', result_json=?, error=?, updated_at=?
                            WHERE job_id=? AND ep_key=?""",
                         (json.dumps(result, ensure_ascii=False), message, now, job_id, key))
            state, report = self.job_outcome([
                dict(status=row['status'], audit=json.loads(row['audit_json'])) for row in conn.execute(
                    'SELECT status, audit_json FROM episodes WHERE job_id=?', (job_id,))])
            conn.execute('UPDATE jobs SET status=?, summary_json=?, error=NULL, updated_at=? WHERE job_id=?',
                         (state, json.dumps(report), now, job_id))
            event = dict(type='episode', job_id=job_id, ep_key=key, stage='save_acknowledged',
                         status='cancelled', message=message, error=message)
            conn.execute('INSERT INTO job_events(job_id,payload_json,created_at) VALUES(?,?,?)',
                         (job_id, json.dumps(event, ensure_ascii=False), now))
            check_project()  # Roll back the decision as well as its evidence if identity changed.
            return True

    def delete_jobs(self, job_ids: list[str], active_statuses: set[str]) -> tuple[list[str], list[str]]:
        placeholders = ",".join("?" for _ in job_ids)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            states = {row["job_id"]: row["status"] for row in conn.execute(
                f"SELECT job_id, status FROM jobs WHERE job_id IN ({placeholders})", job_ids,
            )}
            protected = {row[0] for row in conn.execute(f"""
                SELECT DISTINCT job_id FROM episodes WHERE job_id IN ({placeholders}) AND
                    (json_type(result_json, '$.save_unconfirmed') IS NOT NULL OR
                     json_type(result_json, '$.save_acknowledged') IS NOT NULL)
            """, job_ids)}
            blocked = [job_id for job_id in job_ids if states.get(job_id) in active_statuses or job_id in protected]
            if blocked:
                return [], blocked
            conn.execute(f"DELETE FROM jobs WHERE job_id IN ({placeholders})", job_ids)
            return [job_id for job_id in job_ids if job_id in states], []

    def interrupted_jobs(self) -> list[str]:
        with self._connect() as conn:
            return [row[0] for row in conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('pending','queued','running','committing')"
            )]

    def append_event(self, job_id: str, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO job_events(job_id,payload_json,created_at) VALUES(?,?,?)",
                (job_id, json.dumps(payload, ensure_ascii=False), time.time()),
            )

    def list_events(self, job_id: str, after: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq,payload_json,created_at FROM job_events WHERE job_id=? AND seq>? ORDER BY seq LIMIT 200",
                (job_id, after),
            ).fetchall()
        return [{**json.loads(row[1]), "seq": row[0], "created_at": row[2]} for row in rows]

    def owned_output(self, project_id: str, source_id: str, kind: str, target_name: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT target_id FROM outputs WHERE project_id=? AND source_id=? AND kind=? AND target_name=?",
                (project_id, source_id, kind, target_name),
            ).fetchone()
        return row[0] if row else None

    def record_output(self, project_id: str, source_id: str, kind: str, target_name: str, target_id: str) -> None:
        with self._connect() as conn:
            self._record_output(conn, project_id, source_id, kind, target_name, target_id)

    @staticmethod
    def _record_output(conn: sqlite3.Connection, project_id: str, source_id: str, kind: str, target_name: str, target_id: str) -> None:
        conn.execute(
            """INSERT INTO outputs(project_id,source_id,kind,target_name,target_id) VALUES(?,?,?,?,?)
            ON CONFLICT(project_id,source_id,kind,target_name) DO UPDATE SET target_id=excluded.target_id""",
            (project_id, source_id, kind, target_name, target_id),
        )

    def upsert_episode(
        self,
        job_id: str,
        ep_key: str,
        timeline_id: str,
        timeline_name: str,
        status: str,
        fps: Optional[float] = None,
        plan: Optional[dict[str, Any]] = None,
        audit: Optional[dict[str, Any]] = None,
        result: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
        *,
        cues: Optional[list[dict[str, Any]]] = None,
        output: tuple[str, str, str, str] | None = None,
    ) -> None:
        with self._connect() as conn:
            written = conn.execute(
                """
                INSERT INTO episodes (job_id, ep_key, timeline_id, timeline_name, status, fps, plan_json, audit_json, result_json, error, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, ep_key) DO UPDATE SET
                    status=excluded.status,
                    fps=COALESCE(excluded.fps, episodes.fps),
                    plan_json=excluded.plan_json,
                    audit_json=excluded.audit_json,
                    result_json=excluded.result_json,
                    error=excluded.error,
                    updated_at=excluded.updated_at
                WHERE json_type(episodes.result_json, '$.save_unconfirmed') IS NULL
                  AND json_type(episodes.result_json, '$.save_acknowledged') IS NULL
                """,
                (
                    job_id,
                    ep_key,
                    timeline_id,
                    timeline_name,
                    status,
                    fps,
                    json.dumps(plan or {}, ensure_ascii=False),
                    json.dumps(audit or {}, ensure_ascii=False),
                    json.dumps(result or {}, ensure_ascii=False),
                    error,
                    time.time(),
                ),
            )
            if written.rowcount != 1:
                raise RuntimeError('该集保存核对记录已锁定，不允许覆盖。')
            if cues is not None:
                self._replace_cues(conn, job_id, ep_key, cues)
            if output is not None:
                project_id, kind, target_name, target_id = output
                self._record_output(conn, project_id, timeline_id, kind, target_name, target_id)

    def get_episodes(self, job_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE job_id = ? ORDER BY rowid", (job_id,)
            ).fetchall()
        return [
            {
                "ep_key": r["ep_key"],
                "timeline_id": r["timeline_id"],
                "timeline_name": r["timeline_name"],
                "status": r["status"],
                "fps": r["fps"],
                "plan": json.loads(r["plan_json"]),
                "audit": json.loads(r["audit_json"]),
                "result": json.loads(r["result_json"]),
                "error": r["error"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    # --- Cues ---
    def replace_cues(self, job_id: str, ep_key: str, cues: list[dict[str, Any]]) -> None:
        with self._connect() as conn:
            self._replace_cues(conn, job_id, ep_key, cues)

    @staticmethod
    def _replace_cues(conn: sqlite3.Connection, job_id: str, ep_key: str, cues: list[dict[str, Any]]) -> None:
        conn.execute("DELETE FROM cues WHERE job_id = ? AND ep_key = ?", (job_id, ep_key))
        conn.executemany(
            """
            INSERT INTO cues (job_id, ep_key, cue_idx, start_frame, end_frame, text, source, flags_json, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    job_id,
                    ep_key,
                    idx,
                    int(c["start_frame"]),
                    int(c["end_frame"]),
                    str(c["text"]),
                    str(c.get("source", "asr")),
                    json.dumps(c.get("flags", []), ensure_ascii=False),
                    c.get("confidence"),
                )
                for idx, c in enumerate(cues)
            ],
        )

    def get_cues(self, job_id: str, ep_key: str, flagged_only: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM cues WHERE job_id = ? AND ep_key = ? ORDER BY cue_idx",
                (job_id, ep_key),
            ).fetchall()
        out = []
        for r in rows:
            flags = json.loads(r["flags_json"])
            if flagged_only and not flags:
                continue
            out.append(
                {
                    "cue_idx": r["cue_idx"],
                    "start_frame": r["start_frame"],
                    "end_frame": r["end_frame"],
                    "text": r["text"],
                    "source": r["source"],
                    "flags": flags,
                    "confidence": r["confidence"],
                }
            )
        return out
