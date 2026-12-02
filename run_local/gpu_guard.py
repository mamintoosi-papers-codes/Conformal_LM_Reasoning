"""GPU / heavy-run guard for a single-GPU workstation.

Used by the Jupyter notebooks (and any driver script) to make sure we never
start a second long-running job while the GPU is already busy or another heavy
run holds the lock.
"""
import os
import fcntl
import subprocess

LOCK_PATH = os.path.expanduser("~/.heavy_run.lock")
GPU_BUSY_THRESHOLD = 20  # percent GPU utilisation considered "busy"


def gpu_utilization():
    """Return a list of per-GPU utilisation percentages (ints)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        vals = []
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit():
                vals.append(int(line))
        return vals
    except Exception:
        return []


def gpu_busy(threshold=GPU_BUSY_THRESHOLD):
    vals = gpu_utilization()
    return any(v > threshold for v in vals), vals


def heavy_processes(patterns):
    """Return pgrep lines matching any of the given substrings."""
    found = []
    try:
        out = subprocess.check_output(["pgrep", "-af", "python"],
                                     text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return found
    for line in out.splitlines():
        low = line.lower()
        if any(p.lower() in low for p in patterns):
            found.append(line.strip())
    return found


def acquire_lock():
    fd = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def release_lock(fd):
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        os.close(fd)
    except Exception:
        pass


def guard(threshold=GPU_BUSY_THRESHOLD, patterns=None, verbose=True):
    """Check GPU + processes + lock. Return lock fd, or raise SystemExit."""
    patterns = patterns or []
    busy, vals = gpu_busy(threshold)
    if busy:
        msg = ("GPU is busy (utilization=%s%%). Another heavy run is likely in "
               "progress. Aborting this run.") % (vals,)
        print(msg)
        raise SystemExit(msg)

    procs = [p for p in heavy_processes(patterns)
             if not p.split() or p.split()[0] != str(os.getpid())]
    if procs:
        msg = ("A heavy run is already running:\n" + "\n".join(procs) +
               "\nAborting this run.")
        print(msg)
        raise SystemExit(msg)

    fd = acquire_lock()
    if fd is None:
        msg = ("Another heavy run holds the lock (%s). Aborting this run."
               % LOCK_PATH)
        print(msg)
        raise SystemExit(msg)

    if verbose:
        print("Guard OK: GPU util=%s%%, lock acquired (pid %d)." % (vals, os.getpid()))
    return fd
