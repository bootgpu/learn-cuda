import ctypes

import torch

from bootgpu.problem import ProblemBase


class Problem(ProblemBase):
    # Each score sums up to `d` products of values in [-1, 1], in a different order than cuBLAS.
    atol = 1e-3
    rtol = 1e-4

    def reference(self, A, B, S, m, n, d):
        torch.mm(A, B.t(), out=S)

    def signature(self):
        return {
            "A": (ctypes.c_void_p, "in"),
            "B": (ctypes.c_void_p, "in"),
            "S": (ctypes.c_void_p, "out"),
            "m": (ctypes.c_int, "in"),
            "n": (ctypes.c_int, "in"),
            "d": (ctypes.c_int, "in"),
        }

    def _case(self, a, b):
        A = torch.as_tensor(a, dtype=torch.float32).to(self.device)
        B = torch.as_tensor(b, dtype=torch.float32).to(self.device)
        m, d = A.shape
        n = B.shape[0]
        S = torch.empty(m, n, device=self.device)
        return {"A": A, "B": B, "S": S, "m": m, "n": n, "d": d}

    def _random(self, m, n, d):
        return self._case(torch.empty(m, d).uniform_(-1, 1), torch.empty(n, d).uniform_(-1, 1))

    def examples(self):
        return [
            self._case(
                [[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]],
                [[1.0, 0.0, 1.0], [2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [-1.0, 2.0, 2.0]],
            ),
            self._case([[0.5, 2.0]], [[2.0, 1.0], [-4.0, 0.5], [1.0, -1.0]]),
        ]

    # m, n and d differ in every case but 1x1x1, and none is a multiple of 32: reading B as d x n, mixing up
    # n and d, or skipping the zero fill at the edges fails here. Loading B's tile without the corner turn,
    # or leaving out the padding column, passes: only S is checked.
    def tests(self):
        return [
            self._case([[3.0]], [[-2.0]]),
            # Smaller than one tile in every direction.
            self._random(5, 3, 7),
            # More than one block both ways, and a last phase that is only partly full.
            self._random(40, 36, 37),
            # Vectors of length 1.
            self._random(40, 30, 1),
            # Many more queries than candidates, and the other way round.
            self._random(300, 8, 20),
            self._random(8, 300, 20),
            self._random(90, 90, 100),
            # The longest vectors: 63 phases with TILE = 32, the last one half full.
            self._random(4, 4, 2000),
        ]
