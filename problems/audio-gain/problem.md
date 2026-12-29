Write a GPU program that scales the volume of an audio clip by `gain`: `samples` holds `n` samples, each
is multiplied by `gain`, and the results go into `out`.

```
out[i] = gain × samples[i]
```

::motion{path="learn-cuda/audio-gain"}

The `solve` function is fixed (see `harness.cu`): 256 threads per block and ⌈`n` / 4⌉ threads in all;
thread i handles samples 4i to 4i + 3. `n` need not be a multiple of 4.

Each thread takes 4 consecutive samples, but `float4` brings them back in one instruction: a warp reads
32 × 16 = 512 contiguous bytes, so reads and writes stay coalesced.

## Implementation Requirements

- External libraries are not permitted
- Implement `audioGainKernel`, keeping its name and parameters
- Read and write four samples at a time with `float4`; handle a last group of fewer than four separately
- Do not write `solve`; the judge supplies it
- The final result must be stored in `out`
- Do not modify the input or access memory outside the given arrays

## Example 1:

```
Input:  samples = [0.5, -0.25, 1.0, 0.0, -1.0], n = 5, gain = 2.0
Output: out     = [1.0, -0.5,  2.0, 0.0, -2.0]
```

## Example 2:

```
Input:  samples = [0.8, -0.6, 0.4], n = 3, gain = 0.5
Output: out     = [0.4, -0.3, 0.2]
```

## Constraints

- 1 ≤ `n` ≤ 10,000
- `samples` and `out` each hold `n` contiguous 32-bit floats in GPU memory, each starting on a 16-byte
  boundary
- -1 ≤ `samples[i]` ≤ 1, 0 ≤ `gain` ≤ 4
- The judge checks only the values of `out`; whether you read and write with `float4` is beyond it, but
  it is part of this problem
