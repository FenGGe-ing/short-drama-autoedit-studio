"""Record elapsed time at stages that a user can independently retry."""
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def stage(report, name):
    start = perf_counter()
    print(f'正在{name}', flush=True)
    try:
        yield
    finally:
        seconds = round(perf_counter() - start, 3)
        report.setdefault('timings_s', {})[name] = seconds
        print(f'{name}耗时 {seconds:.2f} 秒', flush=True)
