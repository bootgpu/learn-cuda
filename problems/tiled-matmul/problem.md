Write a GPU program that computes the matrix product P = M × N with shared memory tiling. M has `rows`
rows and `inner` columns, N has `inner` rows and `cols` columns, and the result P has `rows` rows and
`cols` columns; all three are stored in row-major order. The element in row r, column c of P is the dot
product of row r of M and column c of N:

```
P[r][c] = M[r][0] × N[0][c]
        + M[r][1] × N[1][c]
        + …
        + M[r][inner - 1] × N[inner - 1][c]
```

::motion{path="learn-cuda/tiled-matmul"}

All numbers are 32-bit floats. The three sizes are independent of each other, and none has to be a
multiple of `TILE`.

The `solve` function is fixed (see `harness.cu`): each block has `TILE` × `TILE` threads, with `TILE`
taken from the constant defined in your `solution.cu`, and the grid is ⌈`cols` / `TILE`⌉ ×
⌈`rows` / `TILE`⌉. Each thread computes one element of P.

## Implementation Requirements

- External libraries are not permitted
- Implement `tiledMatMulKernel`, keeping its name and parameters
- Use shared memory tiling: phase by phase, load one tile of M and one of N into shared memory, then use
  the two tiles for one stretch of the dot product
- Do not write `solve`; the judge supplies it
- The final result must be stored in `P`
- Do not modify the inputs or access memory outside the given arrays

## Example 1:

```
Input:  rows = 2, cols = 4, inner = 3
        M = [[1.0, 2.0, 3.0],
             [4.0, 5.0, 6.0]]
        N = [[1.0, 0.0,  2.0, -1.0],
             [0.0, 1.0,  1.0,  2.0],
             [1.0, 1.0, -1.0,  1.0]]
Output: P = [[ 4.0,  5.0, 1.0,  6.0],
             [10.0, 11.0, 7.0, 12.0]]
```

## Example 2:

```
Input:  rows = 1, cols = 3, inner = 2
        M = [[2.0, -1.0]]
        N = [[1.0, 0.5,  3.0],
             [4.0, 2.0, -1.0]]
Output: P = [[-2.0, -1.0, 7.0]]
```

## Constraints

- 1 ≤ `rows`, `cols`, `inner`, and `rows` × `inner`, `inner` × `cols` and `rows` × `cols` are each
  ≤ 10,000
- `M` holds `rows` × `inner`, `N` holds `inner` × `cols` and `P` holds `rows` × `cols` contiguous 32-bit
  floats, all in GPU memory
- -10 ≤ matrix elements ≤ 10
