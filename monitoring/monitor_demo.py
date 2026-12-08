
import time
import threading
from types import SimpleNamespace

from monitor import Monitor


def dummy_task(task_id, monitor):

    worker_id = f"worker_{task_id % 4}"

    monitor.task_started(worker_id)

    start = time.time()

    try:
        # Simulate computational workload
        total = 0

        for i in range(500_000):
            total += i * i

        time.sleep(0.3)

        end = time.time()

        event = SimpleNamespace(
            task_id=task_id,
            worker_id=worker_id,
            start=start,
            end=end,
            duration=end - start,
            status="done"
        )

        monitor.task_done(event)

    except Exception as error:

        end = time.time()

        event = SimpleNamespace(
            task_id=task_id,
            worker_id=worker_id,
            start=start,
            end=end,
            duration=end - start,
            status="failed",
            error=str(error)
        )

        monitor.task_failed(event)


def display_monitor(monitor, finished):

    while not finished.is_set():

        data = monitor.snapshot()

        if not data:
            time.sleep(0.5)
            continue

        print("\033[2J\033[H", end="")

        print("=" * 48)
        print("          ROLE 7 MONITORING DEMO")
        print("=" * 48)

        print(f"Elapsed Time:     {data['elapsed_time']:.2f} sec")
        print(f"CPU Usage:        {data['cpu_percent']:.2f}%")
        print(f"RAM Usage:        {data['ram_bytes'] / 1e6:.2f} MB")
        print(f"Peak RAM:         {data['peak_ram'] / 1e6:.2f} MB")
        print(f"Active Workers:   {data['active_workers']}")
        print(f"Completed Tasks:  {data['completed_tasks']}")
        print(f"Failed Tasks:     {data['failed_tasks']}")
        print(f"Compute Time:     {data['compute_time']:.2f} sec")

        print("=" * 48)

        time.sleep(0.5)


def main():

    monitor = Monitor(interval=0.5)

    monitor.start()

    finished = threading.Event()

    display_thread = threading.Thread(
        target=display_monitor,
        args=(monitor, finished),
        daemon=True
    )

    display_thread.start()

    workers = []

    for i in range(20):

        thread = threading.Thread(
            target=dummy_task,
            args=(i, monitor)
        )

        workers.append(thread)
        thread.start()

    for thread in workers:
        thread.join()

    finished.set()
    display_thread.join()

    result = monitor.stop()

    print("\nMonitoring Finished!")
    print("Final Snapshot:", result if result else monitor.snapshot())


if __name__ == "__main__":
    main()
