"""Schedule independent trajectory jobs with bounded concurrent dispatch."""

from concurrent.futures import ThreadPoolExecutor


def schedule(worker, trajectory_ids, concurrency):
    if concurrency == 1:
        return [worker(trajectory_id) for trajectory_id in trajectory_ids]
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="deepread-trajectory") as pool:
        return list(pool.map(worker, trajectory_ids))
