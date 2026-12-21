"""Coalesce Windows directory events and hand them off to the normal index writer."""
from pathlib import Path
import threading
import time

if __package__:
    from .virtual_library_watch import follow
else:
    from virtual_library_watch import follow


class Observer:
    DELAY = 1.5

    def __init__(self, app_dir, reconcile):
        self._index = app_dir / '数据' / '虚拟素材库'
        self._reconcile = reconcile
        self._lock = threading.Lock()
        self._subscriptions = {}
        self._failed = set()
        self._pending = {}
        self._timer = None
        self._due = 0.
        self._closed = False

    def sync(self, state):
        roots = {Path(row['path']) for row in state['roots'] if row['online']} if state['enabled'] else set()
        with self._lock:
            if self._closed:
                return
            # A failed watch (volume removal or notification overflow) may stop
            # delivering events entirely. Reattach it after reconciliation.
            stale = (self._subscriptions.keys() - roots) | (self._subscriptions.keys() & self._failed)
            retired = [self._subscriptions.pop(k) for k in stale]
            self._failed.clear()
            self._pending = {k: v for k, v in self._pending.items() if k in roots}
            added = roots - self._subscriptions.keys()
        for listener in retired:
            listener.close()
        for root in added:
            listener = follow(root, lambda path, base=root: self._post(base, path))
            if listener is not None:
                with self._lock:
                    if not self._closed and root not in self._subscriptions:
                        self._subscriptions[root] = listener
                        continue
                listener.close()

    def _post(self, root, path):
        if path is not None and (not path.is_relative_to(root) or path.is_relative_to(self._index)):
            return
        with self._lock:
            if self._closed:
                return
            if path is None:
                self._failed.add(root)
            self._merge(root, None if path is None else {path.parent})
            self._due = time.monotonic() + self.DELAY
            if self._timer is None:
                self._schedule(self.DELAY)

    def _merge(self, root, folders):
        current = self._pending.setdefault(root, set())
        if folders is None or current is None:
            self._pending[root] = None
        else:
            current.update(folders)
            if len(current) > 1024:
                self._pending[root] = None

    def _schedule(self, delay):
        self._timer = threading.Timer(delay, self._flush)
        self._timer.daemon = True
        self._timer.start()

    def _flush(self):
        with self._lock:
            if self._closed:
                return
            remaining = self._due - time.monotonic()
            if remaining > 0:
                self._schedule(remaining)
                return
            pending, self._pending = self._pending, {}
            self._timer = None
        if pending and not self._reconcile(pending):
            # A scan or a user action is in flight. Do not lose newer changes.
            with self._lock:
                if not self._closed:
                    for root, folders in pending.items():
                        if root in self._subscriptions:
                            self._merge(root, folders)
                    if self._timer is None and self._pending:
                        self._schedule(self.DELAY)

    def close(self):
        with self._lock:
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
            listeners, self._subscriptions = self._subscriptions, {}
            self._pending.clear()
        for listener in listeners.values():
            listener.close()
