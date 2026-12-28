"""Memory placement and progress checks for the bundled single-slot Qwen4 host."""
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
import re
import time

if __package__:
    from . import model_policy
else:
    import model_policy


def cpu_arguments(profile):
    """Run a real CPU retry without changing the model, precision or token limits."""
    arguments = iter(model_policy.placement_overrides(profile["arguments"]))
    result = []
    for arg in arguments:
        name, sep, _ = arg.partition("=")
        if name in {"--gpu-layers", "-ngl", "--n-gpu-layers", "--moe-cache-mib", "--device", "-dev",
                    "--moe-cache-cpu-share"}:
            if not sep:
                next(arguments, None)
        elif name not in {"--mmproj-offload", "--no-mmproj-offload", "--kv-offload", "--no-kv-offload"}:
            result.append(arg)
    return [*result, "--device", "none", "--gpu-layers", "0", "--moe-cache-mib", "0",
            "--no-mmproj-offload", "--no-kv-offload"]


def edit_arguments(profile, memory, *, previous=None):
    """Only change tensor residency. Never shorten the input, the context or the answer."""
    args = model_policy.placement_overrides(profile['arguments'])
    index = args.index('--moe-cache-mib') + 1
    limit = int(args[index])
    # 32K Q8 with the GPU projector used ~3540 MiB before the expert cache
    # on the 8 GiB card. Leave space for Resolve. In full image replays a
    # 256 MiB cache made decoding ~3x slower. Keep at least 512 MiB unless
    # the supplied limit is lower.
    free = memory[0] if memory else None
    cpu_images = '--no-mmproj-offload' in args
    # Even the 512 MiB host uses ~4060 MiB with the 32K vision projector.
    # Move only image encoding if it cannot fit. Measurements on the 8 GiB
    # card put this at ~3063 MiB, with the same pixels and generation limits.
    if (profile.get('_edit_local') and profile.get('_analysis_mode') == 'thorough'
            and free is not None and free < 4060 and not cpu_images
            and '--mmproj-offload' not in args):
        args.append('--no-mmproj-offload')
        cpu_images = True
    size = limit if free is None else next(value for threshold, value in (
        (5850, 1536), (5150, 1024), (4660, 768), (0, 512)
    ) if free >= threshold)
    if previous is not None:
        # A freed allocation alone does not mean the previous cache fits.
        # At the floor a bounded refresh can restore hot GPU allocations.
        old_size = previous[0]
        size = min(size, old_size, 768 if old_size > 768 else 512)
    size = min(limit, size)
    args[index] = str(size)
    return args, (size, cpu_images)


_STEP = re.compile(rb'\| task +(\d+) \| +(prompt processing, n_tokens|n_gen) *= *(\d+)\b')


class HostProgress:
    """Read only fresh, increasing counters from the current host's own log."""
    def __init__(self, path):
        self.path = Path(path)
        self.task = None
        self.high = {}
        self.pending = b''
        try:
            self.offset = self.path.stat().st_size
        except OSError:
            self.offset = None

    def advanced(self):
        if self.offset is None:
            return False
        try:
            with self.path.open('rb') as f:
                end = f.seek(0, 2)
                if end < self.offset:
                    self.offset = None
                    return False
                if end == self.offset:
                    return False
                f.seek(max(self.offset, end-65536))
                chunk = f.read(65536)
                self.offset = f.tell()
        except OSError:
            return False
        lines = (self.pending + chunk).split(b'\n')
        self.pending = lines.pop()[-512:]
        changed = False
        for line in lines:
            match = _STEP.search(line)
            if not match:
                continue
            task, kind, count = match.groups()
            if len(count)>9 or not int(count):
                continue
            if self.task is None:
                self.task = task
            if task == self.task and int(count)>self.high.get(kind, 0):
                self.high[kind] = int(count)
                changed = True
        return changed


def request_with_progress(read_once, *, work, timeout, check_cancel, stop):
    """Issue one non-streaming POST. Extend waiting only for verifiable forward progress."""
    if check_cancel:
        check_cancel()
    progress = HostProgress(Path(work)/'vision_backend.log')
    # The old timeout is now the maximum time with no model progress.
    # Keep a separate finite total limit and retain the ordinary socket
    # timeout on hosts without the bundled progress format.
    hard = max(timeout, min(900, max(600, 2*timeout)))
    start = last = sampled = time.monotonic()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='local-model-read') as worker:
        response = worker.submit(read_once, hard)
        try:
            while True:
                tick = 1. if check_cancel else 5.
                done = wait((response,), timeout=tick).done
                if check_cancel:
                    check_cancel()
                if done:
                    return response.result()
                now = time.monotonic()
                if now-sampled >= 5. or now-last >= timeout:
                    sampled = now
                    if progress.advanced():
                        last = now
                if now-start >= hard or now-last >= timeout:
                    if response.done():
                        return response.result()
                    raise TimeoutError('本地模型达到等待上限' if now-start >= hard else '本地模型长时间没有推进')
        except BaseException:
            # Unblock the one pending HTTP read before joining the worker.
            # stop is bound to this Popen only, never a PID lookup or a service.
            if not response.done():
                stop()
            raise
