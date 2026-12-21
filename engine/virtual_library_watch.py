"""Optional local change notifications for the Windows desktop library."""

from __future__ import annotations

import atexit
from collections.abc import Callable
import os
from pathlib import Path

if __package__:
    from . import virtual_library_scan as scan
else:
    import virtual_library_scan as scan


def _paths(root, event, directories):
    """Windows may supply only half of a rename. Signal uncertainty in that case."""
    old = getattr(event, "OldName", ...)
    names = (event.Name,) if old is ... else (old, event.Name)
    paths = []
    for name in names:
        if not name or "\0" in name:
            return (None,)
        part = Path(name)
        if part.anchor or not part.parts or ".." in part.parts:
            return (None,)
        paths.append(root / part)
    if directories or any(path.suffix.lower() in scan.SUPPORTED_EXTENSIONS for path in paths):
        return tuple(paths)
    return ()


class _Subscription:
    def __init__(self, changed):
        self.changed = changed
        self._listeners = []

    def _emit(self, path):
        # Callbacks run on CLR threads. Do not let a Python exception escape
        # through the event delegate, including while the UI is closing.
        try:
            changed = self.changed
            if changed is not None:
                changed(path)
        except Exception:
            pass

    def listen(self, root, watcher, flags, directories):
        def receive(sender, event):
            try:
                paths = _paths(root, event, directories)
            except Exception:
                paths = (None,)
            for path in paths:
                self._emit(path)

        def failure(sender, event):
            self._emit(None)

        self._listeners.append((watcher, receive, failure))
        watcher.NotifyFilter = flags
        watcher.IncludeSubdirectories = True
        watcher.InternalBufferSize = 32768
        watcher.Created += receive
        watcher.Deleted += receive
        watcher.Renamed += receive
        watcher.Changed += receive
        watcher.Error += failure
        watcher.EnableRaisingEvents = True

    def close(self):
        self.changed = None
        atexit.unregister(self.close)
        listeners, self._listeners = self._listeners, []
        for watcher, receive, failure in listeners:
            try:
                watcher.EnableRaisingEvents = False
                watcher.Created -= receive
                watcher.Deleted -= receive
                watcher.Renamed -= receive
                watcher.Changed -= receive
                watcher.Error -= failure
            except Exception:
                # Initialization may have stopped before all events were wired.
                pass
            try:
                watcher.Dispose()
            except Exception:
                pass


def follow(root: Path, changed: Callable[[Path | None], None]) -> _Subscription | None:
    """Watch an approved root. The owner coalesces hints and verifies changes.

    None as the callback argument means reconcile the root (e.g. event overflow).
    A None return value leaves manual reconciliation available without a CLR.
    """
    if os.name != "nt":
        return None
    subscription = _Subscription(changed)
    try:
        root = scan.normalize_root(root)
        import clr
        clr.AddReference("System")
        from System.IO import FileSystemWatcher, NotifyFilters

        # A deleted path can no longer be statted. Use separate OS filters
        # so arbitrary directory names are retained without watching all data files.
        file_flags = NotifyFilters.FileName | NotifyFilters.Size | NotifyFilters.LastWrite
        subscription.listen(root, FileSystemWatcher(str(root)), file_flags, False)
        subscription.listen(root, FileSystemWatcher(str(root)), NotifyFilters.DirectoryName, True)
        atexit.register(subscription.close)
    except Exception:
        subscription.close()
        return None
    return subscription
