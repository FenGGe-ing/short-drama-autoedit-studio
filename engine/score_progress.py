"""Window notifications scoped to a single local, standalone scoring pass."""
from contextlib import contextmanager
from contextvars import ContextVar

if __package__:
    from .model_api import is_api
else:
    from model_api import is_api


_listener = ContextVar("score_window_listener", default=None)


@contextmanager
def window_progress(job, publish):
    # The planners copy job for individual requests. Keep the callable out of
    # those dictionaries, model cache keys, subprocess input and saved plans.
    local = job.get("_score_workspace") and not is_api(job.get("model_profile"))
    token = _listener.set((job.get("id"), publish) if local else None)
    try:
        yield
    finally:
        _listener.reset(token)


def report_window(job, phase, done, total):
    """Report completed groups. Zero starts the first group, total closes the phase."""
    listener = _listener.get()
    if listener is None or not job.get("_score_workspace") or job.get("id") != listener[0]:
        return
    if (phase not in ("sfx", "music") or type(done) is not int or type(total) is not int
            or total < 1 or not 0 <= done <= total):
        return
    listener[1](phase, done, total)
