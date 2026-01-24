"""
Reference CPU implementation of 2D convolution.

This function serves as the model for verification against 
FPGA-accelerated implementations.
"""

import numpy as np

def conv2d_ref(input_tensor, weight, bias):
    """
    input_tensor: (C_in, H, W)
    weight: (C_out, C_in, K, K)
    bias: (C_out,)
    """
    C_out, C_in, K, _ = weight.shape
    _, H, W = input_tensor.shape

    out_h = H - K + 1
    out_w = W - K + 1

    output = np.zeros((C_out, out_h, out_w), dtype=np.float32)

    for co in range(C_out):
        for ci in range(C_in):
            for i in range(out_h):
                for j in range(out_w):
                    region = input_tensor[ci, i:i+K, j:j+K]
                    output[co, i, j] += np.sum(region * weight[co, ci])
        output[co] += bias[co]

    return output
