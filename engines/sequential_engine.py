"""Sequential engine: the reference every other engine copies (Role 1).

One process, no parallelism. The loop below is the algorithm all engines follow:
    data -> chunks -> [process_chunk over all chunks -> combine] until done
"""
import time

from contracts import ExperimentConfig, RunResult, load_problem, timed_task


def run(config: ExperimentConfig, stop_event=None, on_progress=None) -> RunResult:
    problem = load_problem(config.problem)
    data = problem.make_data(config.params, config.seed)          # not timed
    chunks = problem.make_chunks(data, config.params, config.chunk_size, config.seed)
    state = problem.initial_state(data, config.params, config.seed)

    result = RunResult(mode="sequential")
    max_iter = int(config.params.get("max_iter", 1))
    t0 = time.perf_counter()  # total_time: one process, so perf_counter is fine and precise on Windows
    done, iteration = False, 0
    while not done:
        partials = []
        for i, chunk in enumerate(chunks):
            if stop_event is not None and stop_event.is_set():
                result.error = "stopped"
                result.total_time = time.perf_counter() - t0
                return result
            partial, event = timed_task(problem.process_chunk, chunk, state, "main", iteration)
            partials.append(partial)
            result.task_events.append(event)
            if on_progress:
                on_progress(min(1.0, (iteration + (i + 1) / len(chunks)) / max_iter),
                            {"mode": "sequential", "iteration": iteration, "active_workers": 1,
                             "completed": len(result.task_events), "failed": 0})
        state, done = problem.combine(partials, state)  # already in chunk-ID order
        iteration += 1

    result.total_time = time.perf_counter() - t0
    result.compute_time = sum(e.duration for e in result.task_events)
    result.iterations = iteration
    result.final_output = state
    return result
