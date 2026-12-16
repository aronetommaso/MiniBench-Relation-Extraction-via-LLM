"""Windows file contention handling for the frozen pilot, outside live dispatch."""
import runpy
import time

from experiments import persistence


def resilient_atomic(write):
    def atomic(path, data, *, immutable=False):
        for attempt in range(10):
            try:
                # Association may checkpoint identical values several times.
                if path.name == 'decisions.json' and path.is_file() and path.read_bytes() == data:
                    return
                return write(path, data, immutable=immutable)
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 9:
                    raise
                delay = min(0.1 * 2**attempt, 3)
                print(f'Windows locked {path.name}. Retrying local write in {delay:g}s.', flush=True)
                time.sleep(delay)
    return atomic


if __name__ == '__main__':
    persistence.atomic = resilient_atomic(persistence.atomic)
    runpy.run_module('deepreadUQ.hard_v2.run', run_name='__main__')
