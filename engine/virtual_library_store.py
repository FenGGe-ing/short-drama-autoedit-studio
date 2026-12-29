"""Private virtual-library index. Only a completed scan replaces the public view."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing, contextmanager
import json
from pathlib import Path
import re
import sqlite3
import stat


ROLES = ("music", "sfx")
IMPORT_CACHE = "分类匹配缓存.json.gz"
HASH = re.compile(r"[a-f0-9]{64}\Z")
COUNTERS = ("total", "music", "sfx", "duplicates", "missing", "pending", "failed", "matched")
_VERSION = 1
_APP_ID = 0x564C4942
_SCHEMA = """
CREATE TABLE settings (
    id INTEGER PRIMARY KEY CHECK (id=1), enabled INTEGER NOT NULL,
    last_scan TEXT NOT NULL, scanning INTEGER NOT NULL, counts TEXT NOT NULL
);
INSERT INTO settings VALUES (1,0,'',0,'{}');
CREATE TABLE roots (
    path TEXT PRIMARY KEY, role TEXT NOT NULL, online INTEGER NOT NULL, count INTEGER NOT NULL DEFAULT 0
);
-- The checkpoint contains no candidate decisions. Never expose a partially
-- enumerated directory, even when restarting after a killed decoder.
CREATE TABLE proofs (path TEXT PRIMARY KEY, stamp TEXT NOT NULL, sha TEXT NOT NULL);
CREATE TABLE assets (
    sha TEXT PRIMARY KEY, pcm TEXT NOT NULL, acoustic TEXT NOT NULL, analysis TEXT NOT NULL,
    ref_sha TEXT NOT NULL, ref_kind TEXT NOT NULL, ref_category TEXT NOT NULL
);
CREATE TABLE files (
    root TEXT NOT NULL REFERENCES roots(path) ON DELETE CASCADE,
    path TEXT NOT NULL, stamp TEXT NOT NULL, sha TEXT NOT NULL,
    hint TEXT NOT NULL, category TEXT NOT NULL, status TEXT NOT NULL, error TEXT NOT NULL,
    PRIMARY KEY(root,path)
);
CREATE INDEX by_file ON files(path);
CREATE TABLE manual (sha TEXT PRIMARY KEY, kind TEXT NOT NULL);
-- Imported evidence cannot create paths, local file proofs, reference aliases or PCM equivalence.
CREATE TABLE imported (
    sha TEXT PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL, analysis TEXT NOT NULL
);
CREATE TABLE published (
    path TEXT PRIMARY KEY, root TEXT NOT NULL, stamp TEXT NOT NULL, sha TEXT NOT NULL,
    canonical TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL, category TEXT NOT NULL
);
CREATE INDEX by_role ON published(kind, canonical, path);
CREATE INDEX by_identity ON published(canonical);
"""


def empty_state():
    return dict(enabled=False, busy=False, phase="idle", message="", roots=[], last_scan="",
                counts=dict.fromkeys(COUNTERS, 0), progress={"done": 0, "total": 0})


def _check_node(path, *, directory=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
        raise ValueError("素材库数据目录或索引文件不是独立的本地文件，请检查链接和目录权限。")
    return True


def index_path(app_dir, *, create=False):
    folder = Path(app_dir)
    for part in ("数据", "虚拟素材库"):
        folder = folder / part
        if create:
            folder.mkdir(exist_ok=True)
        _check_node(folder, directory=True)
    db = folder / "library.sqlite"
    for suffix in ("", "-journal", "-wal", "-shm"):
        _check_node(folder / (db.name + suffix))
    return db


def _configure(db, *, initialize=False):
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA foreign_keys=ON")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    app_id = db.execute("PRAGMA application_id").fetchone()[0]
    if (initialize and not version and not app_id
            and db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone() is None):
        db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA +
                         f"PRAGMA application_id={_APP_ID}; PRAGMA user_version={_VERSION}; COMMIT;")
    elif (app_id, version) != (_APP_ID, _VERSION):
        raise ValueError("素材库索引版本不兼容，请保留现有数据并检查工作台版本。")
    return db


def _refresh_references(db, directory, *, readonly):
    """Reconcile v1 checkpoints without opening media or the retired engine gzip.

    A successful scan used to persist reference votes and canonical aliases even
    with no imported records. Like the scanner, require matching active imports
    for both endpoints. Never let a later import validate an orphan retroactively.
    """
    cache = directory / IMPORT_CACHE
    sql = "SELECT a.sha FROM assets a WHERE a.ref_sha!=''"
    if cache.is_file() and not cache.is_symlink() and cache.stat().st_nlink == 1:
        sql += """ AND NOT EXISTS (
            SELECT 1 FROM imported i JOIN imported c ON c.sha=a.ref_sha
            WHERE i.sha=a.sha AND i.source='reference' AND c.source='reference'
              AND i.kind=a.ref_kind AND c.kind=a.ref_kind)"""
    expired = {row[0] for row in db.execute(sql)}
    if not expired:
        return
    if readonly:
        # Candidate lookup can precede the first writer. Project the corrected
        # counts, review queue and candidates within this read-only snapshot.
        db.execute('CREATE TEMP TABLE settings AS SELECT * FROM main.settings')
        db.execute('CREATE TEMP TABLE published AS SELECT * FROM main.published LIMIT 0')
        publish(db, expired=expired)
    else:
        # Persist only derived evidence and the resulting view, atomically. Keep
        # local measurements, proofs, paths, explicit choices and imports intact.
        with db:
            db.executemany("UPDATE assets SET ref_sha='',ref_kind='',ref_category='' WHERE sha=?",
                           ((sha,) for sha in expired))
            publish(db)


@contextmanager
def reader(app_dir):
    db_path = index_path(app_dir)
    if not _check_node(db_path):
        yield None
        return
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        _configure(db)
        db.execute("BEGIN")
        _refresh_references(db, db_path.parent, readonly=True)
        yield db


@contextmanager
def writer(app_dir):
    """Serialize writers across hosts without blocking candidate reads during decoding."""
    db_path = index_path(app_dir, create=True)
    lock = db_path.with_name("maintenance.lock")
    _check_node(lock)
    # An OS-backed SQLite reservation is automatically released on process exit.
    with closing(sqlite3.connect(lock, timeout=0)) as guard:
        try:
            guard.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ValueError("素材库正在由其他工作台维护或目录不可写，请稍后重试。") from exc
        with closing(sqlite3.connect(db_path, timeout=3)) as db:
            _configure(db, initialize=True)
            _refresh_references(db, db_path.parent, readonly=False)
            yield db


def snapshot(db):
    state = empty_state()
    if db is not None:
        settings = db.execute("SELECT * FROM settings WHERE id=1").fetchone()
        state["enabled"] = bool(settings["enabled"])
        state["last_scan"] = settings["last_scan"]
        state["imported"] = db.execute("SELECT COUNT(*) FROM imported").fetchone()[0]
        state["counts"].update(json.loads(settings["counts"]))
        state["roots"] = [dict(path=row["path"], role=row["role"], online=bool(row["online"]), count=row["count"])
                          for row in db.execute("SELECT * FROM roots ORDER BY rowid")]
        if settings["scanning"]:
            state.update(phase="interrupted", message="上次扫描未结束，已保留原索引和核验进度。")
    return state


def _canonical_ids(rows):
    """Join only trusted historical aliases and locally measured full PCM identities."""
    aliases, by_pcm = {}, {}
    reference = {r["ref_sha"] for r in rows if r["ref_sha"]}

    def find(key):
        while key in aliases:
            aliases[key] = aliases.get(aliases[key], aliases[key])
            key = aliases[key]
        return key

    def merge(a, b):
        a, b = find(a), find(b)
        if a != b:
            keep, other = sorted((a, b), key=lambda k: (k not in reference, k))
            aliases[other] = keep

    for row in rows:
        sha, pcm = row["sha"], row["pcm"]
        if row["ref_sha"]:
            merge(sha, row["ref_sha"])
        if pcm:
            merge(sha, by_pcm.setdefault(pcm, sha))
    return {r["sha"]: find(r["sha"]) for r in rows}


def _resolve_group(rows, canonical, manual, imported):
    votes = defaultdict(set)
    for sha in {canonical, *(r["sha"] for r in rows)}:
        if sha in manual:
            votes[0, "manual"].add(manual[sha])
        if sha in imported:
            kind, source = imported[sha]
            if kind in ROLES or (kind == "ignore" and source == "manual"):
                votes[3 if source == "manual" else 6, "imported"].add(kind)
    for r in rows:
        if r["role"] in ROLES:
            votes[1, "role"].add(r["role"])
        if r["ref_kind"] in ROLES:
            votes[2, "reference"].add(r["ref_kind"])
        if r["hint"] in ROLES:
            votes[4, "text"].add(r["hint"])
        if r["acoustic"] in ROLES and not r["path"].lower().endswith(".mp4"):
            votes[5, "acoustic"].add(r["acoustic"])
    if not votes:
        return "unknown", "unknown"
    priority = min(votes)
    kinds = votes[priority]
    return (next(iter(kinds)) if len(kinds) == 1 else "unknown"), priority[1]


def publish(db, *, expired=()):
    """Rebuild counts, review queue and role candidates in the caller's one transaction."""
    manual = dict(db.execute("SELECT sha,kind FROM manual"))
    imported = {s: (k, src) for s, k, src in db.execute("SELECT sha,kind,source FROM imported")}
    rows = list(db.execute("""
        SELECT f.path,f.root,f.stamp,f.sha,f.hint,f.category,r.role,
               a.pcm,a.acoustic,a.ref_sha,a.ref_kind,a.ref_category
          FROM files f JOIN roots r ON r.path=f.root JOIN assets a ON a.sha=f.sha
         WHERE f.status='ok' AND r.online=1
         ORDER BY (r.role='auto'), length(r.path) DESC, f.path
    """))
    # Strip the entire invalid binding before grouping: removing the vote alone
    # would still let an obsolete alias merge independent files and leak labels.
    for i, row in enumerate(rows):
        if row['ref_sha'] or row['ref_kind']:
            evidence = (row['ref_kind'], 'reference')
            if (row['sha'] in expired or imported.get(row['sha']) != evidence
                    or imported.get(row['ref_sha']) != evidence):
                rows[i] = dict(row, ref_sha='', ref_kind='', ref_category='')
    ids = _canonical_ids(rows)
    groups, paths = defaultdict(list), set()
    for row in rows:
        if row["path"] not in paths:
            paths.add(row["path"])
            groups[ids[row["sha"]]].append(row)
    stats = dict.fromkeys(COUNTERS, 0)
    entries = []
    for canonical, group in groups.items():
        kind, source = _resolve_group(group, canonical, manual, imported)
        if kind != "ignore":
            stats["total"] += 1
            stats[kind if kind in ROLES else "pending"] += 1
            stats["matched"] += int(any(row["ref_sha"] for row in group))
            stats["duplicates"] += len(group) - 1
        for row in group:
            # Retain the catalogue's label as a text hint, never as a measured emotion.
            category = row["ref_category"] if row["ref_kind"] == kind else ""
            if not category and row["hint"] in ("unknown", kind):
                category = row["category"]
            entries.append((row["path"], row["root"], row["stamp"], row["sha"], canonical, kind, source, category))
    db.execute("DELETE FROM published")
    db.executemany("INSERT INTO published VALUES (?,?,?,?,?,?,?,?)", entries)
    for status, count in db.execute("""
        SELECT worst, count(*) FROM (
            SELECT f.path, max(CASE WHEN NOT r.online OR f.status='missing' THEN 0
                                    WHEN f.status='failed' THEN 1 ELSE 2 END) AS worst
            FROM files f JOIN roots r ON f.root=r.path GROUP BY f.path
        ) GROUP BY worst
    """):
        if status in (0,1):
            stats["failed" if status else "missing"] = count
    db.execute("UPDATE settings SET counts=?", (json.dumps(stats),))
    return stats


def review(db, offset, limit):
    if db is None:
        return [], 0
    rows = db.execute("""
        SELECT min(path) AS path,kind,source FROM published WHERE kind='unknown'
        GROUP BY canonical ORDER BY path LIMIT ? OFFSET ?
    """, (limit, offset))
    total = db.execute("SELECT count(DISTINCT canonical) FROM published WHERE kind='unknown'").fetchone()[0]
    return [dict(row) for row in rows], total


def classify(db, path, kind):
    # Compare the UI string as a database key only. Do not normalize, open or stat it.
    match = db.execute("SELECT canonical,kind FROM published WHERE path=?", (path,)).fetchone()
    if not match:
        raise ValueError("只能分类已登记且扫描通过的素材。")
    canonical, previous = match
    with db:
        db.execute("""INSERT OR REPLACE INTO manual (sha,kind)
                      SELECT sha,? FROM published WHERE canonical=? UNION SELECT ?,?""",
                   (kind, canonical, canonical, kind))
        # A correction changes one content identity, not the entire catalogue.
        db.execute("""UPDATE published SET source='manual',kind=?,
                         category=CASE WHEN kind=? THEN category ELSE '' END
                      WHERE canonical=?""", (kind, kind, canonical))
        if kind != previous:
            count, matched = db.execute("""
                SELECT count(*),max(a.ref_sha!='') FROM published p JOIN assets a ON a.sha=p.sha
                WHERE p.canonical=?
            """, (canonical,)).fetchone()
            stats = json.loads(db.execute("SELECT counts FROM settings").fetchone()[0])
            for label, sign in ((previous, -1), (kind, 1)):
                if label != "ignore":
                    stats["total"] += sign
                    stats[label if label in ROLES else "pending"] += sign
                    stats["duplicates"] += sign * (count - 1)
                    stats["matched"] += sign * matched
            db.execute("UPDATE settings SET counts=?", (json.dumps(stats),))


def export_rows(db):
    for row in db.execute("""
        SELECT DISTINCT p.sha,p.kind,p.source,a.analysis
        FROM published p JOIN assets a ON p.sha=a.sha ORDER BY p.sha
    """):
        yield dict(sha256=row["sha"], kind=row["kind"], source=row["source"],
                   analysis=json.loads(row["analysis"]))


def merge_hints(db, records):
    local = dict(db.execute("SELECT sha,kind FROM manual"))
    existing = {s: (k, source, info) for s, k, source, info in db.execute("SELECT * FROM imported")}
    added, conflicts = [], 0
    for record in records:
        sha, kind, source = record["sha256"], record["kind"], record["source"]
        data = json.dumps(record["analysis"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        if sha in local and local[sha] != kind:
            conflicts += 1
        elif sha in existing:
            conflicts += int(existing[sha] != (kind, source, data))
        else:
            added.append((sha, kind, source, data))
    if added:
        with db:
            db.executemany("INSERT INTO imported VALUES (?,?,?,?)", added)
            publish(db)
    return len(added), conflicts
