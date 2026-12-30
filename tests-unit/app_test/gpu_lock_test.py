import multiprocessing as mp
import os
import time

import pytest

from app.gpu_lock import GpuLock

pytestmark = pytest.mark.skipif(os.name == "nt", reason="fcntl")
ctx = mp.get_context("spawn")


def _worker(path, name, jobs, log):
    lock = GpuLock(path)
    for _ in range(jobs):
        lock.acquire()
        log.put(("start", name, time.monotonic()))
        time.sleep(0.1)
        log.put(("end", name, time.monotonic()))
        if lock.contended():
            lock.release()
    lock.release()


def _hold_and_die(path, ready):
    lock = GpuLock(path)
    lock.acquire()
    ready.set()
    time.sleep(0.3)
    os._exit(9)


def test_never_two_owners_and_turns_alternate(tmp_path):
    path, log = str(tmp_path / "gpu"), ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(path, n, 6, log)) for n in "ab"]
    [p.start() for p in procs]
    events = sorted((log.get(timeout=30) for _ in range(24)), key=lambda e: e[2])
    [p.join(10) for p in procs]
    assert [e[0] for e in events] == ["start", "end"] * 12
    order = [e[1] for e in events if e[0] == "start"]
    first_b = order.index("b") if order[0] == "a" else order.index("a")
    assert first_b <= 6
    both = order[first_b:]
    assert sum(x != y for x, y in zip(both, both[1:])) >= 4


def test_idle_owner_sees_waiter(tmp_path):
    a, b = GpuLock(str(tmp_path / "gpu")), GpuLock(str(tmp_path / "gpu"))
    assert a.acquire() and not a.contended()
    polls = iter([False, False, True])
    seen = []

    def abort():
        seen.append(a.contended())
        return next(polls)

    assert b.acquire(abort) is False
    assert seen == [True, True, True]
    assert not a.contended() and not b.held


def test_crash_frees_the_gpu(tmp_path):
    path, ready = str(tmp_path / "gpu"), ctx.Event()
    p = ctx.Process(target=_hold_and_die, args=(path, ready))
    p.start()
    assert ready.wait(20)
    lock = GpuLock(path)
    assert lock.acquire()
    p.join(5)


def test_disabled_without_env(monkeypatch):
    monkeypatch.delenv("COMFY_GPU_LOCK", raising=False)
    assert GpuLock.from_env() is None
