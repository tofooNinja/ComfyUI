"""One GPU, several ComfyUI processes: take turns instead of running out of VRAM.

Set COMFY_GPU_LOCK to a file that all instances on the same machine share (containers:
a hostPath). The instance that holds the lock is the only one that may have models
loaded. It KEEPS the lock while idle, so its models stay cached, and gives it up (after
unloading) as soon as another instance asks. flock() is dropped by the kernel when a
process dies, so a crash cannot leave the GPU locked.

A second file, <path>.wait, says that somebody is waiting: waiters hold it shared, the
owner tests it with a non-blocking exclusive lock.
"""
import fcntl
import logging
import os
import resource
import time

POLL_SECONDS = 0.25
HANDOVER_SECONDS = 5.0


class GpuLock:
    def __init__(self, path: str):
        self.path = path
        self.held = False
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
        self._lock = os.open(path, flags, 0o666)
        self._wait = os.open(path + ".wait", flags, 0o666)

    @classmethod
    def from_env(cls):
        path = os.environ.get("COMFY_GPU_LOCK")
        if not path:
            return None
        # A crashed process keeps the lock and its VRAM until its core dump is written:
        # minutes for a process full of model weights, and the other instance waits.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        return cls(path)

    @staticmethod
    def _try(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def acquire(self, should_abort=lambda: False) -> bool:
        """Block until this process owns the GPU. False: should_abort() became true."""
        if self.held:
            return True
        if self._try(self._lock):
            self.held = True
            return True
        logging.info("GPU is in use by another ComfyUI instance, waiting for it")
        started = time.monotonic()
        fcntl.flock(self._wait, fcntl.LOCK_SH)
        try:
            while not self._try(self._lock):
                if should_abort():
                    return False
                time.sleep(POLL_SECONDS)
            self.held = True
        finally:
            fcntl.flock(self._wait, fcntl.LOCK_UN)
        logging.info("Got the GPU after %.1f s", time.monotonic() - started)
        return True

    def contended(self) -> bool:
        """Is another instance waiting? Only meaningful for the owner."""
        if self._try(self._wait):
            fcntl.flock(self._wait, fcntl.LOCK_UN)
            return False
        return True

    def release(self):
        """Give the GPU up. Unload the models first."""
        if not self.held:
            return
        fcntl.flock(self._lock, fcntl.LOCK_UN)
        self.held = False
        # flock is not fair: with prompts of our own queued we would win the lock right
        # back. Stay out of the way until the waiter has it.
        deadline = time.monotonic() + HANDOVER_SECONDS
        while self.contended() and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS / 5)
