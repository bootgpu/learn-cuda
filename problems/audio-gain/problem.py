import ctypes

import torch

from bootgpu.problem import ProblemBase


class Problem(ProblemBase):
    atol = 1e-6
    rtol = 1e-6

    def reference(self, samples, out, n, gain):
        torch.mul(samples, gain, out=out)

    def signature(self):
        return {
            "samples": (ctypes.c_void_p, "in"),
            "out": (ctypes.c_void_p, "out"),
            "n": (ctypes.c_int, "in"),
            "gain": (ctypes.c_float, "in"),
        }

    def _case(self, samples, gain):
        samples = torch.as_tensor(samples, dtype=torch.float32).to(self.device)
        return {"samples": samples, "out": torch.empty_like(samples), "n": samples.numel(), "gain": gain}

    def _random(self, n):
        return self._case(torch.empty(n).uniform_(-1, 1), round(torch.empty(1).uniform_(0, 4).item(), 2))

    # solve launches one thread per four samples. Stopping at the last full float4 leaves out's last n % 4
    # cells unwritten; writing the tail as a whole float4 lands in the judge's guard bytes past out.
    def examples(self):
        return [
            self._case([0.5, -0.25, 1.0, 0.0, -1.0], 2.0),
            self._case([0.8, -0.6, 0.4], 0.5),
        ]

    def tests(self):
        return [
            self._random(1),
            self._random(2),
            self._random(4),
            self._random(7),
            # Past one block of 256 threads (1024 samples), with n % 4 = 1, 2, 3 and 0.
            self._random(1001),
            self._random(2050),
            self._random(4099),
            self._random(8192),
            self._random(10000),
        ]
