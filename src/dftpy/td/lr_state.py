"""
The state the coupled recursion carries: valence field plus d amplitudes.
"""
import numpy as np


class LRState:
    # x is the valence field, q the amplitudes of the explicit d oscillators.
    # q is empty without a d block, so one recursion serves both cases.

    __slots__ = ("x", "q")

    def __init__(self, x, q=None):
        self.x = x
        self.q = np.zeros(0) if q is None else np.asarray(q, dtype=float)

    @property
    def has_d(self):
        return self.q.size > 0

    def __add__(self, other):
        return LRState(self.x + other.x, self.q + other.q)

    def __sub__(self, other):
        return LRState(self.x - other.x, self.q - other.q)

    def __mul__(self, c):
        return LRState(self.x * c, self.q * c)

    __rmul__ = __mul__

    def __truediv__(self, c):
        return LRState(self.x / c, self.q / c)

    def zeros_like(self):
        return LRState(np.zeros_like(self.x), np.zeros_like(self.q))
