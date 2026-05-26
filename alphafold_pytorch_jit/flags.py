import os
_is_fp16 = "AF2_BF16" in os.environ or "AF2_FP16" in os.environ
def is_fp16():
    return _is_fp16