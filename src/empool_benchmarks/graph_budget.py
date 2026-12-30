"""Wall-clock accounting for one Linux benchmark case, across Slurm allocations."""
import json
import os
import signal
import subprocess
import time

TERMINAL = {"done", "TIME", "OOM (GPU)", "OOM (CPU)"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def total_seconds(record):
    """Only the display uses calendar time. Enforcement uses monotonic time."""
    seconds = record.get("seconds", 0.)
    if record["status"] == "running":
        seconds += max(0., time.time() - record["attempts"][-1]["started_unix"])
    return seconds


def _save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _job():
    if "SLURM_ARRAY_JOB_ID" in os.environ:
        return f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    return os.getenv("SLURM_JOB_ID")


def _account(folder, state, elapsed, status, reason):
    item = state["attempts"][-1]
    start = item["start"]
    phases = folder / "phase.json"
    events = {"startup": start}
    if phases.exists():
        events.update(_read(phases))
    points = list(events.items()) + [("end", start + elapsed)]
    for (name, t), (_, stop) in zip(points, points[1:]):
        durations = state["phase_seconds"]
        durations[name] = durations.get(name, 0.) + max(0., stop - t)
    state["seconds"] += elapsed
    if state["seconds"] >= state["limit"] and not status.startswith("OOM"):
        status, reason = "TIME", "cumulative wall-clock limit reached"
    item.update(seconds=elapsed, status=status, reason=reason)
    state.update(status=status, reason=reason)
    _save(folder / "budget.json", state)
    print(f"{status}: {state['seconds']:.2f}/{state['limit']} s {reason}", flush=True)
    return status


def reconcile(folder):
    """Recover from a hard scheduler kill only with a matching accounting record."""
    from filelock import FileLock

    with FileLock(str(folder / ".budget.lock"), timeout=0):
        state = _read(folder / "budget.json")
        last = state["attempts"][-1]
        job = last["job"]
        if not job or state["status"] not in ("running", "failed"):
            raise ValueError("expected an interrupted Slurm job")
        output = subprocess.check_output(
            ["sacct", "-X", "-n", "-P", "-j", job, "--format=JobID,State,ElapsedRaw"], text=True)
        rows = [line.split("|") for line in output.splitlines() if line.split("|")[0] == job]
        if len(rows) != 1 or len(rows[0]) != 3:
            raise ValueError(f"ambiguous or missing sacct record for {job}")
        _, result, seconds = rows[0]
        result = result.split()[0].rstrip("+")
        if result not in ("OUT_OF_MEMORY", "TIMEOUT", "PREEMPTED", "CANCELLED", "NODE_FAIL", "FAILED"):
            raise ValueError(f"cannot reconcile Slurm state {result}")
        if state["status"] == "failed":
            if result != "OUT_OF_MEMORY":
                raise ValueError("failed attempt already accounted for")
            state["status"] = last["status"] = "OOM (CPU)"
            state["reason"] = last["reason"] = result
            _save(folder / "budget.json", state)
            return
        # With no final heartbeat use the whole allocation, including its launch overhead.
        status = "OOM (CPU)" if result == "OUT_OF_MEMORY" else "paused"
        _account(folder, state, float(seconds), status, result)


def supervise(folder, limit, command):
    from filelock import FileLock

    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".budget.lock"), timeout=0):
        path = folder / "budget.json"
        if path.exists():
            state = _read(path)
            if state["limit"] != limit or state["status"] == "running":
                raise RuntimeError("budget changed or incomplete attempt. Check sacct and reconcile first.")
            if state["status"] in TERMINAL:
                print(f"Skipping terminal case {folder}: {state['status']}")
                return state["status"]
        else:
            if any((folder / p).exists() for p in ("parts", "spread.pt", "last.pt", "summary.json")):
                raise ValueError("refusing an unaccounted cache or checkpoint")
            state = dict(limit=limit, seconds=0., attempts=[], phase_seconds={})
        for name in ("phase.json", "failure.json", "outcome.json"):
            (folder / name).unlink(missing_ok=True)
        start = time.monotonic()
        deadline = start + limit - state["seconds"]
        state["attempts"].append(dict(job=_job(), start=start, started_unix=time.time()))
        state.update(status="running", reason="")
        _save(path, state)

        stop = []
        watched = (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)
        previous = {sig: signal.signal(sig, lambda s, frame: stop.append(s)) for sig in watched}
        process = None
        status, reason = "failed", "worker launch failed"
        try:
            process = subprocess.Popen(command, start_new_session=True,
                                       env=dict(os.environ, EMPOOL_BUDGET_PARENT=str(os.getpid())))
            while not stop and process.poll() is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    process.wait(timeout=min(left, 0.5))
                except subprocess.TimeoutExpired:
                    pass
            outcome = folder / "outcome.json"
            if process.returncode == 0 and (folder / "summary.json").exists():
                status, reason = "done", ""
            elif outcome.exists():
                error = _read(outcome)
                status, reason = error["status"], error["error"]
            elif stop:
                status, reason = "paused", signal.Signals(stop[0]).name
            else:
                reason = f"worker exit {process.returncode}"
        finally:
            try:
                # A process group includes spawned preprocessing workers.
                if process is not None and process.returncode != 0:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                status = _account(folder, state, time.monotonic() - start, status, reason)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        return status
