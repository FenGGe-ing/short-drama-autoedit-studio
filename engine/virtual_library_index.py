"""Background scan of registered audio directories using trusted local evidence."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
from time import monotonic

if __package__:
    from . import virtual_library_scan as scan, virtual_library_store as store
    from . import virtual_library_changes as changes
    from .library_audio import PCM_ALGORITHM, analyze_audio
else:
    import virtual_library_scan as scan
    import virtual_library_store as store
    import virtual_library_changes as changes
    from library_audio import PCM_ALGORITHM, analyze_audio


def _active_reference(db, data_dir):
    """Only the data-directory cache backed by active imports can supply aliases."""
    path = Path(data_dir) / store.IMPORT_CACHE
    if db is None or not path.is_file():
        # Cumulative updates deliberately leave the retired engine catalogue on
        # disk, including local edits. Its existence is not an active import.
        return {}
    hints = dict(db.execute("SELECT sha,kind FROM imported WHERE source='reference'"))
    if not hints or path.is_symlink() or path.stat().st_nlink != 1:
        return {}
    if __package__:
        from .library_reference import load_reference
    else:
        from library_reference import load_reference
    return {sha: row for sha, row in load_reference(path).items()
            if hints.get(sha) == row["kind"] == hints.get(row["canonical_sha256"])}


def _cancelled(cancel):
    if cancel():
        raise InterruptedError("扫描已停止。")


def _pcm(analysis):
    """Never combine sketches, rates, channel counts, layouts or algorithm versions."""
    key = analysis.get("pcm_sha256")
    rate, channels = analysis.get("sample_rate"), analysis.get("channels")
    if not (isinstance(key, str) and store.HASH.fullmatch(key) and type(rate) is int and rate > 0
            and type(channels) is int and channels > 0 and analysis.get("pcm_sha256_algorithm") == PCM_ALGORITHM):
        raise ValueError("未取得完整的本地音频摘要。")
    return json.dumps([PCM_ALGORITHM, rate, channels, analysis.get("channel_layout"), key], separators=(",", ":"))


class _Checkpoint:
    """Batch small independent writes, including confirmed work before cancellation."""

    def __init__(self, db, runtime, reference, cancel):
        self.db, self.runtime, self.reference, self.cancel = db, runtime, reference, cancel
        self.proofs = {p: (s, h) for p, s, h in db.execute("SELECT path,stamp,sha FROM proofs")}
        self.known = {r[0]: tuple(r[1:]) for r in db.execute(
            "SELECT sha,pcm,ref_sha,ref_kind,ref_category FROM assets")}
        self.new_assets, self.new_proofs = {}, []
        self.updated = False
        self.last_flush = monotonic()

    def flush(self):
        if not self.new_proofs and not self.new_assets:
            return
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO assets VALUES (?,?,?,?,?,?,?)", self.new_assets.values())
            self.db.executemany("INSERT OR REPLACE INTO proofs VALUES (?,?,?)", self.new_proofs)
        self.new_assets.clear()
        self.new_proofs.clear()
        self.last_flush = monotonic()

    def _measure(self, path):
        info = analyze_audio(path, ffmpeg=self.runtime / "ffmpeg.exe", ffprobe=self.runtime / "ffprobe.exe",
                             cancel=self.cancel)
        duration = info.get("duration_s")
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("无法核实音频时长。")
        return (_pcm(info), info.get("kind_hint", "unknown"),
                json.dumps(info, allow_nan=False, separators=(",", ":")))

    def _evidence(self, path, sha):
        match = self.reference.get(sha)
        ref = (match["canonical_sha256"], match["kind"], match["category"]) if match else ("", "", "")
        previous = self.known.get(sha)
        pcm = previous[0] if previous else ""
        if previous and previous[1:] == ref and (match or pcm.startswith('["' + PCM_ALGORITHM + '",')):
            return None
        if match:
            # Already proven by the file digest. Do not decode an entire
            # pre-verified catalogue on every new computer.
            if previous:
                row = self.db.execute("SELECT acoustic,analysis FROM assets WHERE sha=?", (sha,)).fetchone()
                acoustic, data = row
            else:
                acoustic, data = "unknown", "{}"
        else:
            pcm, acoustic, data = self._measure(path)
        return (sha, pcm, acoustic, data, *ref)

    def compare_wrappers(self, staged, progress, total):
        """Probe a catalogue hit only if a local non-hit could be its rewrap.

        Catalogue durations are rounded. Duration shortlists pairs, but only
        the full local PCM key can connect their identities in store.publish.
        """
        if not self.reference:
            return
        probes, measured, unmatched = {}, set(), {}
        for items in staged.values():
            for record in items or ():
                if record[6] != "ok":
                    continue
                sha = record[3]
                pcm, ref, *_ = self.known[sha]
                # Incremental scans can retain sibling rows from an older
                # catalogue. Never probe them as part of the current import.
                if ref and sha not in self.reference:
                    continue
                if not ref:
                    unmatched[sha] = pcm
                elif pcm:
                    measured.add(pcm)
                elif self.reference[sha].get("duration_s"):
                    probes.setdefault(sha, record)
        if not probes or not unmatched:
            return
        wanted = defaultdict(set)
        for sha, data in self.db.execute("SELECT sha,analysis FROM assets WHERE ref_sha='' AND pcm!=''"):
            _cancelled(self.cancel)
            if sha in unmatched and unmatched[sha] not in measured:
                wanted[round(json.loads(data)["duration_s"] * 100)].add(unmatched[sha])
        for sha, record in probes.items():
            _cancelled(self.cancel)
            bucket = round(self.reference[sha]["duration_s"] * 100)
            if not any(wanted.get(k) for k in range(bucket-1, bucket+2)):
                continue
            root, name, stamp = record[:3]
            path = Path(name)
            progress("analyzing", f"正在核对可能重复的录音 {path.name}", total, total)
            try:
                if scan.file_stamp(path, Path(root)) != stamp:
                    raise ValueError("核对时文件已变化，请重新扫描。")
                pcm, acoustic, data = self._measure(path)
                if scan.file_stamp(path, Path(root)) != stamp:
                    raise ValueError("核对时文件已变化，请重新扫描。")
            except InterruptedError:
                raise
            except (ValueError, OSError):
                # An unavailable comparison must never assert equivalence.
                continue
            _, *ref = self.known[sha]
            self.known[sha] = (pcm, *ref)
            self.new_assets[sha] = (sha, pcm, acoustic, data, *ref)
            self.updated = True
            for k in range(bucket-1, bucket+2):
                if k in wanted:
                    wanted[k].discard(pcm)
            if len(self.new_assets) >= 32 or monotonic() - self.last_flush >= 1:
                self.flush()

    def inspect(self, root, path, full):
        _cancelled(self.cancel)
        key = str(path)
        stamp = scan.file_stamp(path, root)
        old = self.proofs.get(key)
        changed = full or not old or old[0] != stamp or old[1] not in self.known
        sha = scan.hash_file(path, cancel=self.cancel) if changed else old[1]
        if not store.HASH.fullmatch(sha):
            raise ValueError("文件摘要无效。")
        asset = self._evidence(path, sha)
        if (changed or asset) and scan.file_stamp(path, root) != stamp:
            raise ValueError("扫描期间文件发生变化，请重新扫描。")
        if asset:
            self.updated = True
            self.known[sha] = (asset[1], *asset[4:])
            self.new_assets[sha] = asset
        if changed:
            self.proofs[key] = (stamp, sha)
            self.new_proofs.append((key, stamp, sha))
        if len(self.new_proofs) >= 128 or monotonic() - self.last_flush >= 1:
            self.flush()
        hint, category = scan.text_hint(path, root)
        return (str(root), key, stamp, sha, hint, category, "ok", "")


def _commit(db, staged, cancel, changed, directories):
    with db:
        for root, items in staged.items():
            _cancelled(cancel)
            if items is None:
                if db.execute("UPDATE roots SET online=0 WHERE path=? AND online=1", (root,)).rowcount:
                    changed = True
                continue
            changes.save_directories(db, root, directories[root])
            old = {r["path"]: tuple(r) for r in db.execute(
                "SELECT * FROM files WHERE root=? AND status!='missing'", (root,))}
            updates = [record for record in items if old.pop(record[1], None) != record]
            if old or updates:
                changed = True
                db.executemany("UPDATE files SET status='missing' WHERE root=? AND path=?",
                               ((root, path) for path in old))
                db.executemany("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?)", updates)
            count = sum(row[6] == "ok" for row in items)
            if db.execute("UPDATE roots SET online=1,count=? WHERE path=? AND (online=0 OR count!=?)",
                          (count, root, count)).rowcount:
                changed = True
        stats = store.publish(db) if changed else store.snapshot(db)["counts"]
        _cancelled(cancel)
        db.execute("UPDATE settings SET scanning=0,last_scan=?", (datetime.now().isoformat(timespec="seconds"),))
    return stats


def maintain(db, data_dir, runtime, *, full, cancel, progress, updates=None):
    roots = [Path(r[0]) for r in db.execute("SELECT path FROM roots ORDER BY rowid")]
    if not roots or not db.execute("SELECT enabled FROM settings").fetchone()[0]:
        raise ValueError("请先启用素材库并添加目录。")
    # Crash/cancellation may have checkpointed newer evidence for a previously
    # published hash. Reconcile it even if the path list itself is unchanged.
    interrupted = bool(db.execute("SELECT scanning FROM settings").fetchone()[0])
    if interrupted or full:
        updates = None
    if updates is not None:
        roots = [root for root in roots if root in updates]
        if not roots:
            return "idle", ""
    with db:
        db.execute("UPDATE settings SET scanning=1")
    locations, staged, directories = {}, {}, {}
    total = done = 0
    cache = None
    try:
        for root in roots:
            _cancelled(cancel)
            progress("scanning", f"正在检查目录 {root.name}", 0, total)
            try:
                marks = directories[str(root)] = {}
                dirty = updates.get(root) if updates is not None else None
                if dirty is None:
                    paths = list(scan.iter_audio_files(root, cancel=cancel, exclude=(data_dir,), directories=marks))
                    retained = []
                else:
                    scan.normalize_root(root)
                    paths, retained = changes.changed_files(db, root, dirty, marks, {data_dir}, cancel)
            except InterruptedError:
                raise
            except OSError:
                staged[str(root)] = None  # keep the last successful inventory for this root
                continue
            locations[root] = (paths, retained)
            total += len(paths)
        _cancelled(cancel)
        cache = _Checkpoint(db, runtime, _active_reference(db, data_dir), cancel) if total else None
        try:
            for root, (paths, records) in locations.items():
                for path in paths:
                    progress("analyzing", f"正在核验 {path.name}", done, total)
                    try:
                        records.append(cache.inspect(root, path, full))
                    except InterruptedError:
                        raise
                    except (ValueError, OSError) as exc:
                        records.append((str(root), str(path), "", "", "unknown", "", "failed", str(exc)[:250]))
                    done += 1
                try:
                    scan.normalize_root(root)
                except OSError:
                    staged[str(root)] = None
                else:
                    staged[str(root)] = records
            if cache:
                cache.flush()
                comparison = staged
                if updates is not None and cache.updated:
                    # Compare equivalent recordings across independent roots, too.
                    comparison = dict(staged)
                    for name, in db.execute("SELECT path FROM roots WHERE online=1"):
                        if name not in staged:
                            comparison[name] = list(db.execute(
                                "SELECT * FROM files WHERE root=? AND status='ok'", (name,)))
                cache.compare_wrappers(comparison, progress, total)
        finally:
            if cache:
                cache.flush()
        _cancelled(cancel)
        progress("publishing", "正在更新可用素材和重复记录。", done, total)
        stats = _commit(db, staged, cancel, interrupted or bool(cache and cache.updated), directories)
    except BaseException:
        if not interrupted and not (cache and cache.updated):
            with db:
                db.execute("UPDATE settings SET scanning=0")
        raise
    offline, registered = db.execute("SELECT SUM(online=0), COUNT(*) FROM roots").fetchone()
    if offline == registered:
        return "offline", "登记目录均不可用，已保留原索引。请连接目录后重新扫描。"
    if offline or stats["failed"]:
        return "partial", f"可用 {stats['music'] + stats['sfx']} 项，离线目录 {offline} 个，读取失败 {stats['failed']} 项。"
    if not stats["total"]:
        return "empty", "目录中没有可用音频，请检查目录和文件格式。"
    return "done", f"可用 {stats['music'] + stats['sfx']} 项，待确认 {stats['pending']} 项，重复副本 {stats['duplicates']} 个。"
