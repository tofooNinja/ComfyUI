import mmap

import numpy
import torch

import comfy.utils


def test_mapped_weights_are_announced_to_the_kernel(tmp_path, monkeypatch):
    path = tmp_path / "weights.bin"
    path.write_bytes(bytes(1024 * 1024))
    mapped = torch.from_numpy(numpy.memmap(path, mode="c", dtype=numpy.uint8, offset=100))
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(mapped, requires_grad=False)
    module.small = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    calls = []
    monkeypatch.setattr(comfy.utils, "_madvise", lambda: lambda a, n, advice: calls.append((a.value, n.value, advice)))
    comfy.utils.read_ahead_weights(module).join()
    start = mapped.data_ptr()
    assert calls[0][0] == start - start % mmap.PAGESIZE
    assert all(a % mmap.PAGESIZE == 0 and advice == 3 for a, _, advice in calls)
    assert sum(n for _, n, _ in calls) == mapped.numel() + start % mmap.PAGESIZE


def test_real_call_and_nothing_to_do():
    module = torch.nn.Linear(1024, 1024)
    comfy.utils.read_ahead_weights(module).join()
    assert comfy.utils.read_ahead_weights(torch.nn.Module()) is None
