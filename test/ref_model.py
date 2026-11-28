"""Bit-exact reference model of TinyTPU. Every hardware result must match this."""
import numpy as np

def tinytpu_ref(A, B, relu, shift):
    C = A.astype(np.int64) @ B.astype(np.int64)
    if relu:
        C = np.maximum(C, 0)
    C = C >> shift                                   # arithmetic shift (floor)
    lo, hi = (0, 255) if relu else (-128, 127)
    return np.clip(C, lo, hi)
