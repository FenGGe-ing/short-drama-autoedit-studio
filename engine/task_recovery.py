"""One Windows byte-range lock shared by the desktop host and both workers."""
from contextlib import contextmanager
from pathlib import Path


def episode_id(value):
    text = str(value)
    if not text.isascii() or not text.isdecimal() or int(text) <= 0:
        raise ValueError("集号须为正整数")
    return str(int(text))


def episode_directory(work, value):
    """Preserve an existing zero-padded folder, but never guess between two plans."""
    root = Path(work) / '分集'
    canonical = root / episode_id(value)
    legacy = root / str(value)
    if legacy == canonical or not legacy.is_dir():
        return canonical
    if canonical.is_dir():
        raise ValueError(f'同一集存在两个工作目录，请核对 {canonical.name} 与 {legacy.name}。')
    return legacy


@contextmanager
def own_worker(work, *, existing_only=False):
    import msvcrt

    # A read-only probe must not manufacture evidence of an interrupted run.
    path = Path(work) / '.运行锁'
    with path.open('r+b' if existing_only else 'a+b') as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise ValueError('此任务已有进程正在运行。') from error
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def resume_flag(status, job):
    """Call only after checking task identity and, for running jobs, ownership."""
    state = status.get('state')
    if job.get('plan_only') is True and (
        state == 'completed' or (state == 'running' and status.get('native_pending') is True)
    ):
        return '--resume-native'
    if state in ('failed', 'partial', 'cancelled', 'running'):
        return '--resume'
    return None
