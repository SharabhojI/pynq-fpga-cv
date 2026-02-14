"""
Reference CPU implementation of 2D convolution.

This function serves as the model for verification against 
FPGA-accelerated implementations.
"""

import numpy as np

def conv2d_ref(input_tensor, weight, bias):
    """
    Vectorized NumPy reference implementation.

    input_tensor : shape (IN_C, IN_H, IN_W)
    weight       : shape (OUT_C, IN_C, K, K)
    bias         : shape (OUT_C,)
    """

    IN_C, IN_H, IN_W = input_tensor.shape
    OUT_C, _, K, _ = weight.shape

    OUT_H = IN_H - K + 1
    OUT_W = IN_W - K + 1

    # Create sliding window view of input
    # Shape becomes:
    # (IN_C, OUT_H, OUT_W, K, K)
    windows = np.lib.stride_tricks.sliding_window_view(
        input_tensor, (K, K), axis=(1, 2)
    )

    # Expand dims for broadcasting
    # windows: (IN_C, OUT_H, OUT_W, K, K)
    # weight:  (OUT_C, IN_C, K, K)
    windows = windows[:, :, :, :, :]                       # (IN_C, OH, OW, K, K)
    weight_exp = weight[:, :, :, :]                        # (OUT_C, IN_C, K, K)

    # Perform convolution via broadcasting + sum
    # Result shape: (OUT_C, OUT_H, OUT_W)
    output = np.einsum(
        "cxyij,ocij->oxy",
        windows,
        weight_exp
    )

    # Add bias
    output += bias[:, None, None]

    return output