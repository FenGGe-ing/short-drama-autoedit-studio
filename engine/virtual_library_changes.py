"""Folder clocks are inexpensive discovery hints, never proof of file identity."""

from collections import defaultdict
from datetime import datetime
import os
from pathlib import Path

if __package__:
    from . import virtual_library_scan as scan, virtual_library_store as store
else:
    import virtual_library_scan as scan
    import virtual_library_store as store


def save_directories(db, root, marks):
    # An optional cache for v1 indexes, committed with the corresponding inventory.
    db.execute("""CREATE TABLE IF NOT EXISTS directory_state (
        root TEXT NOT NULL REFERENCES roots(path) ON DELETE CASCADE,
        path TEXT NOT NULL, modified_ns INTEGER NOT NULL, PRIMARY KEY(root,path))""")
    db.execute("DELETE FROM directory_state WHERE root=?", (root,))
    db.executemany("INSERT INTO directory_state VALUES (?,?,?)",
                   ((root, str(path), stamp) for path, stamp in marks.items()))


def _directories(db, root):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='directory_state'").fetchone():
        saved = {Path(p): stamp for p, stamp in db.execute(
            "SELECT path,modified_ns FROM directory_state WHERE root=?", (str(root),))}
        if root in saved:
            return saved
    # Older releases know only file paths and a second-resolution scan time.
    # Recover their parents from SQLite, without walking the disk or opening media.
    last = db.execute("SELECT last_scan FROM settings").fetchone()[0]
    cutoff = int(datetime.fromisoformat(last).timestamp() + 1) * 1_000_000_000 if last else 0
    known = {root: -cutoff}
    parents = {os.path.dirname(p) for p, in db.execute(
        "SELECT path FROM files WHERE root=? AND status!='missing'", (str(root),))}
    for parent in parents:
        folder = Path(parent)
        if folder.is_relative_to(root):
            while folder not in known:
                known[folder] = -cutoff
                folder = folder.parent
    return known


def on_open(app_dir, closed):
    """Only inspect folder metadata. None for one root means reconcile that root."""
    updates = {}
    with store.reader(app_dir) as db:
        if db is None or not db.execute("SELECT enabled FROM settings").fetchone()[0]:
            return updates
        for name, online in db.execute("SELECT path,online FROM roots"):
            root = Path(name)
            try:
                scan.normalize_root(root)
            except OSError:
                if online:
                    updates[root] = None
                continue
            if not online:
                updates[root] = None
                continue
            dirty = set()
            for path, stamp in _directories(db, root).items():
                if closed():
                    return {}
                if not path.is_relative_to(root) or '..' in path.parts:
                    continue
                try:
                    current = scan.directory_stamp(path)
                except OSError:
                    dirty.add(path.parent if path != root else root)
                else:
                    # A negative marker represents the cutoff of an older index.
                    changed = current > -stamp if stamp < 0 else current != stamp
                    if changed:
                        dirty.add(path)
            if dirty:
                updates[root] = dirty
    return updates


def changed_files(db, root, dirty, marks, excluded, cancel):
    """Enumerate changed folders and new subtrees. Reuse siblings from the last transaction."""
    prior = _directories(db, root)
    children = defaultdict(list)
    for folder in prior:
        if folder != root:
            children[folder.parent].append(folder)
    # If an event names a folder created since the last publish, discover its
    # nearest known parent first. Never use an event path to open a file.
    refresh = set()
    for folder in dirty:
        if not folder.is_relative_to(root) or '..' in folder.parts:
            continue
        while folder not in prior:
            folder = folder.parent
        refresh.add(folder)
    reuse = set()
    paths = []
    todo = [root]
    while todo:
        scan._check_cancel(cancel)
        directory = todo.pop()
        if directory in prior and directory not in refresh:
            marks[directory] = prior[directory]
            reuse.add(str(directory))
            todo.extend(children.get(directory, ()))
        else:
            marks[directory] = scan.directory_stamp(directory)
            subdirs, files = scan.read_directory(directory, cancel, excluded)
            paths.extend(files)
            todo.extend(reversed(subdirs))
    retained = []
    if reuse:
        for row in db.execute("SELECT * FROM files WHERE root=? AND status!='missing'", (str(root),)):
            if os.path.dirname(row['path']) in reuse:
                retained.append(tuple(row))
    return paths, retained
