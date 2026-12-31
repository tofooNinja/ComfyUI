"""Makes the GGUF custom node (ComfyUI-GGUF) fast with ROCm. Applied after the custom nodes are loaded.

1. It maps its files itself, so it gets the same read-ahead as load_torch_file.
2. Unloading copied every weight back from the GPU into new RAM: minutes for a 15 GB model, and
   another 15 GB of RAM. Quantized weights never change (LoRAs are applied while computing), so
   the mapped file still has them: hand that out again.
"""
import logging
import sys

import torch

import comfy.utils


def _read_ahead():
    try:
        from gguf import GGUFReader
    except ImportError:
        return
    init = GGUFReader.__init__

    def init_with_read_ahead(self, path, *args, **kwargs):
        comfy.utils._read_ahead(path)
        init(self, path, *args, **kwargs)

    GGUFReader.__init__ = init_with_read_ahead


def _device_argument(args, kwargs):
    """The device of a plain .to(device), None if it does anything else as well."""
    device = kwargs.get("device", args[0] if args else None)
    dtype = kwargs.get("dtype", args[1] if len(args) > 1 else None)
    if dtype is not None or kwargs.get("copy") or not isinstance(device, (str, torch.device)):
        return None
    return torch.device(device)


def keep_file_weights(tensor_class, is_plain):
    """tensor_class: the node's GGMLTensor. is_plain(tensor): not quantized, may be patched in place."""
    to = tensor_class.to

    def to_keeping_origin(self, *args, **kwargs):
        device = _device_argument(args, kwargs)
        if device is None or is_plain(self):
            return to(self, *args, **kwargs)
        origin = getattr(self, "file_weight", None)
        if device.type == "cpu" and self.device.type != "cpu" and origin is not None:
            new = tensor_class(origin, tensor_type=self.tensor_type, tensor_shape=self.tensor_shape, patches=list(self.patches))
            new.file_weight = origin
            return new
        if self.device.type == "cpu" and device.type != "cpu":
            # An alias, not self: Module.to() may swap the data of self for the copy on the GPU.
            origin = self.as_subclass(torch.Tensor)
            self.file_weight = origin
        new = to(self, *args, **kwargs)
        if origin is not None:
            new.file_weight = origin
        return new

    tensor_class.to = to_keeping_origin


def apply():
    _read_ahead()
    for module in list(sys.modules.values()):
        tensor_class = getattr(module, "GGMLTensor", None)
        is_quantized = getattr(module, "is_quantized", None)
        if isinstance(tensor_class, type) and callable(is_quantized):
            keep_file_weights(tensor_class, lambda tensor: not is_quantized(tensor))
            logging.info("GGUF: weights are kept in the mapped file, unloading copies nothing")
            return
