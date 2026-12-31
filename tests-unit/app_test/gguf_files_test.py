import torch

from app.gguf_files import keep_file_weights


def tensor_class():
    class T(torch.Tensor):
        def __init__(self, *args, tensor_type, tensor_shape, patches=[], **kwargs):
            super().__init__()
            self.tensor_type, self.tensor_shape, self.patches = tensor_type, tensor_shape, patches

        def __new__(cls, *args, tensor_type, tensor_shape, patches=[], **kwargs):
            return super().__new__(cls, *args, **kwargs)

        def to(self, *args, **kwargs):
            new = super().to(*args, **kwargs)
            new.tensor_type, new.tensor_shape, new.patches = self.tensor_type, self.tensor_shape, list(self.patches)
            return new

        def detach(self):
            return self

    return T


def test_unloading_returns_the_file_weight():
    T = tensor_class()
    keep_file_weights(T, lambda t: t.tensor_type == "F32")
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(T(torch.arange(8.0), tensor_type="Q8", tensor_shape=(8,)), requires_grad=False)
    address = module.weight.data_ptr()
    for _ in range(2):  # "meta" stands in for the GPU
        module.to(torch.device("meta"))
        assert module.weight.device.type == "meta"
        module.weight.patches = ["lora"]
        module.to(torch.device("cpu"))
        assert module.weight.data_ptr() == address
        assert module.weight.tolist() == list(range(8))
        assert module.weight.tensor_type == "Q8" and module.weight.patches == ["lora"]


def test_plain_weights_and_conversions_are_left_alone():
    T = tensor_class()
    keep_file_weights(T, lambda t: t.tensor_type == "F32")
    assert not hasattr(T(torch.ones(2), tensor_type="F32", tensor_shape=(2,)).to("meta"), "file_weight")
    quantized = T(torch.ones(2), tensor_type="Q8", tensor_shape=(2,))
    assert quantized.to(torch.float64).dtype == torch.float64
    assert not hasattr(quantized, "file_weight")
