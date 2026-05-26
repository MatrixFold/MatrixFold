import torch
import kblas_op
from alphafold_pytorch_jit.flags import is_fp16
class Linear_t(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super(Linear_t, self).__init__(in_features, out_features, bias)
        self.weight = torch.nn.Parameter(self.weight)
        if bias:
            self.bias = torch.nn.Parameter(self.bias)

    def forward(self, input):
        if is_fp16():
            input = input.to(torch.float16)
        return kblas_op.linear_t(input, self.weight.to(input.dtype), self.bias.to(input.dtype))