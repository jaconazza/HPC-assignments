# Double Tiling (OpenMP + CUDA)

## 1. Only use of Shared memory

The first idea is to use the shared memory in the kernel update function.
In fact, threads in the same block share part of the information needed to compute the update of their element.
The entire matrix is subdivided into grid blocks, and each element is associated with a thread that must update it:

`A[i][j] = A[i][j] - multipliers[i] * A[k][j]`, with `k` as the pivot row and `i > k`.

The threads on the same block column share the same pivot row element used for the update, while threads on the same row use the same multiplier.
Given this reuse, the idea is to load, for each block, the useful part of the multipliers column and of the pivot row directly into shared memory, so that all the threads read the data from there instead of accessing DRAM.

This is implemented in two parallel steps:

- Threads on the first block row load into shared memory the corresponding pivot row element (on the same column).
- Threads on the first block column load into shared memory the corresponding multiplier.

All the other threads wait for the data to be ready using the `__syncthreads()` CUDA function.
This implementation makes all the useful data ready in shared memory when the threads compute the update, but it carries an important disadvantage.

The actual reuse involves only two small vectors, and the gain of this optimization is minimal.
Moreover, the synchronization cost is much higher than the actual gain, and for this reason it results in an overall slowdown.

## 2. Idea of Double Tiling

The idea consists of optimizing the tiled version implemented in OpenMP (documentation available in the `OpenMP/docs` folder) by offloading the Schur complement computation to the GPU.
In fact, this operation has the highest cost of the entire tiled LU decomposition, accounting for 91% of the total execution time.

More specifically, the Schur complement is a kind of GEMM (general matrix multiplication), where the block in position (i,j) is updated by subtracting from itself the product of the L matrix on the same i-row and the U matrix on the j-column.
The L and U matrices are computed using TFS (triangular forward substitution) in the previous step of the iteration.

This GEMM can be optimized by subdividing that specific block into smaller "micro-tiles", which are used to load the data into shared memory, increasing data reuse within the same grid block of threads.
The U and L matrices are also subdivided into micro-tiles with the same dimension as the computed tiles, so that they fit entirely in shared memory.
Each thread computes one element of the GEMM, and:

- Threads on the same grid row use the same L row
- Threads on the same grid column use the same U column

For this reason there is a much higher amount of reuse compared to the approach presented in point 1.

In this version, each thread loads into shared memory the elements in its own (i,j) position of the L and U tiles, making them available to the other threads for the computation.
After that, the control flow moves on to the next tiles of the U and L matrices, repeating the same steps until the whole computation is done.
As a result, at every iteration each thread accesses global memory only for its 2 corresponding elements of the U and L matrices, and finds all the others directly in shared memory, optimizing the accesses.

## 3. Results

This table shows a comparison of the shared memory efficiency and stall % of time of each presented version (only shared, double tiling).

Legend of the data:

- **Shared memory efficiency**: the ratio between the bytes requested by the threads and the bytes directly found in shared memory. A higher value represents a better usage of shared memory.
- **Synchronization stalls %**: defines the amount (in %) of the stalled time due to synchronization between threads of the same grid block.
- **DRAM requests stalls %**: defines the amount (in %) of the stalled time due to DRAM requests.

The stall percentages are computed over the total number of stalls, not over the execution time.

| Version | Shared memory efficiency % | Synchronization stalls % | DRAM requests stalls % |
| --- | --- | --- | --- |
| Classic (`lu_classic.cu`) | – | 0.0 | 79.5 |
| Only shared (`lu_shared.cu`) | 45.2 | 9.7 | 67.6 |
| Double tiling (`lu_optimized.cu`) | 70.0 | 14.4 | 2.9 |

As we can see, the tiled version has a better usage of shared memory, where the 70% of the byte requested are directly taken from there and not from dram, otpimizing the access, compared to the 45% efficienty of the classical approach using shared memory.

Moreover, the stalls due to memory accesses drop sharply in the double tiled version.
In fact, only 2.9% of the stalls are due to global memory accesses, compared to 67.6% in the shared approach and 79.5% in the approach without shared memory.

| Dataset | N | Only shared (`lu_shared.cu`) | Double tiling (`lu_optimized.cu`) |
| --- | --- | --- | --- |
| MINI | 32 | 1.03x | 1.72x |
| SMALL | 128 | 0.55x | 2.47x |
| STANDARD | 1024 | 0.67x | 1.11x |
| LARGE | 2000 | 0.66x | 1.96x |
| EXTRALARGE | 4000 | 0.69x | 2.27x |

Also, double tiling has a speedup of 2.27x with respect to the classic version using UVM (`lu_classic.cu`), while the shared version has a slowdown (0.69x).

## 4. Conclusion

In conclusion, double tiling is a technique that uses a first level of tiling to compute the TFS blocks in parallel, and applies a second level of micro-tiling on the trailing submatrix to optimize the Schur complement (GEMM) on the GPU.
The overall result is a 5.4x speedup compared to the original sequential version of the LU decomposition, and a 1.3x speedup with respect to the OpenMP-only tiling.
