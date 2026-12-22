# Experiment 6: Memory Optimization in CUDA

> **Course / Section:** Memory Systems and Synchronization | Lab Manual  
> **Topic:** Coalesced vs. uncoalesced global memory access, naive matrix multiplication, and execution-time comparison  
> **Language:** CUDA C/C++

---

## 1. Aim

To study how the global-memory access pattern of a CUDA kernel affects performance by:

1. Comparing an **uncoalesced** and a **coalesced** (shared-memory tiled) matrix transpose.
2. Running a **naive** matrix multiplication kernel as a memory-bound baseline.
3. Measuring execution time on the GPU with CUDA events and computing effective bandwidth (GB/s), GFLOPS, and speedup.

### Learning Outcomes

- Explain memory coalescing and its impact on global-memory bandwidth.
- Write and launch 2D CUDA kernels using `dim3` grids and blocks.
- Use shared memory with padding (`[TILE][TILE + 1]`) to eliminate bank conflicts and turn strided writes into coalesced writes.
- Time asynchronous CUDA kernels accurately with CUDA events (warm-up launch + averaged repeats).
- Verify GPU outputs against a CPU reference.

---

## 2. Theory Summary

### Memory Coalescing

GPU threads execute in groups of 32 called **warps**. When all 32 threads in a warp access contiguous addresses in global memory, the hardware merges them into a few wide memory transactions. Strided accesses trigger up to 32 separate transactions and waste fetched bytes.

| Metric | Coalesced | Uncoalesced |
| :--- | :--- | :--- |
| Thread `i` address | `base + i` | `base + i * N` (stride `N`) |
| Transactions per warp | Few (1–4) | Up to 32 |
| Effective bandwidth | Close to peak | Small fraction of peak |

### Kernels Implemented

1. **`transposeNaive` (Uncoalesced):** Each thread reads `in[y * N + x]` (row-wise, coalesced) and writes `out[x * N + y]` (column-wise, stride `N`, uncoalesced).
2. **`transposeCoalesced` (Shared-Memory Tile):** Each `32 × 32` block loads a tile into `__shared__ float tile[32][33]` with coalesced reads, calls `__syncthreads()`, swaps block indices, and writes the transposed tile back with coalesced writes. The `+1` column padding avoids shared-memory bank conflicts.
3. **`matMulNaive` (Baseline):** Launched with `16 × 16` thread blocks. Each thread computes one element `C[row][col]` by iterating `k = 0..N-1`, issuing 2 global memory reads per multiply-add with no data reuse.

### Performance Formulas

| Quantity | Formula |
| :--- | :--- |
| Effective bandwidth (transpose) | `(2 × N × N × 4 bytes) / time` |
| Floating-point rate (matmul) | `(2 × N³ ops) / time` |
| Speedup (transpose) | `time(uncoalesced) / time(coalesced)` |

---

## 3. Environment

| Component | Details |
| :--- | :--- |
| **GPU** | NVIDIA RTX 4500 Ada Generation |
| **Compute Capability** | `8.9` |
| **CUDA Compiler** | `cuda_12.4.r12.4/compiler.34097967_0` (`nvcc`) |
| **OS / Shell** | Linux (WSL) |

---

## 4. Build & Run

```bash
# Compile
nvcc -O2 -o exp6 exp6.cu

# Run with default sizes (transpose N = 4096, matmul N = 1024)
./exp6

# Run with custom sizes (transpose N = 2048, matmul N = 512)
./exp6 2048 512
```

> **Note:** On GPUs where an explicit target architecture is required, pass `-arch=sm_89` (or the appropriate compute capability for your GPU).

---

## 5. Execution Output

### Screenshot

![Experiment 6 Execution Screenshot](execution_screenshot.png)

### Raw Output Log (from screenshot)

```text
Build cuda_12.4.r12.4/compiler.34097967_0
$ nvcc -O2 -o exp6 exp6.cu

$ ./exp6
GPU: NVIDIA RTX 4500 Ada Generation (compute capability 8.9)

=== PART A: Matrix transpose (N = 4096) ===
Uncoalesced :    0.726 ms |   184.8 GB/s | PASS
Coalesced   :    0.369 ms |   363.3 GB/s | PASS
Speedup (uncoalesced / coalesced) = 1.97x

=== PART B: Naive matrix multiplication (N = 1024) ===
Naive matmul:    0.901 ms |  2383.8 GFLOPS | PASS

=== SUMMARY ===
Transpose uncoalesced : 0.726 ms
Transpose coalesced   : 0.369 ms
Naive matmul          : 0.901 ms

$ ./exp6
GPU: NVIDIA RTX 4500 Ada Generation (compute capability 8.9)

=== PART A: Matrix transpose (N = 4096) ===
Uncoalesced :    0.730 ms |   183.9 GB/s | PASS
Coalesced   :    0.373 ms |   360.3 GB/s | PASS
Speedup (uncoalesced / coalesced) = 1.96x

=== PART B: Naive matrix multiplication (N = 1024) ===
Naive matmul:    0.898 ms |  2390.4 GFLOPS | PASS

=== SUMMARY ===
Transpose uncoalesced : 0.730 ms
Transpose coalesced   : 0.373 ms
Naive matmul          : 0.898 ms

$ ./exp6
GPU: NVIDIA RTX 4500 Ada Generation (compute capability 8.9)

=== PART A: Matrix transpose (N = 4096) ===
Uncoalesced :    0.730 ms |   184.0 GB/s | PASS
Coalesced   :    0.369 ms |   363.4 GB/s | PASS
Speedup (uncoalesced / coalesced) = 1.98x

=== PART B: Naive matrix multiplication (N = 1024) ===
Naive matmul:    0.900 ms |  2386.9 GFLOPS | PASS

=== SUMMARY ===
Transpose uncoalesced : 0.730 ms
Transpose coalesced   : 0.369 ms
Naive matmul          : 0.900 ms

$ ./exp6 2048 512
GPU: NVIDIA RTX 4500 Ada Generation (compute capability 8.9)

=== PART A: Matrix transpose (N = 2048) ===
Uncoalesced :    0.177 ms |   190.1 GB/s | PASS
Coalesced   :    0.028 ms |  1198.1 GB/s | PASS
Speedup (uncoalesced / coalesced) = 6.30x

=== PART B: Naive matrix multiplication (N = 512) ===
Naive matmul:    0.122 ms |  2199.3 GFLOPS | PASS

=== SUMMARY ===
Transpose uncoalesced : 0.177 ms
Transpose coalesced   : 0.028 ms
Naive matmul          : 0.122 ms
```

---

## 6. Observation Table

### Default Sizes (`./exp6` — 3 Runs & Average)

| Kernel | Matrix Size (`N`) | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Avg Time (ms) | Avg Speedup | Avg Throughput | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transpose: Uncoalesced | 4096 | 0.726 | 0.730 | 0.730 | 0.729 | `1.00x` (baseline) | 184.2 GB/s | PASS |
| Transpose: Coalesced | 4096 | 0.369 | 0.373 | 0.369 | 0.370 | **`1.97x`** | 362.3 GB/s | PASS |
| Naive Matrix Multiplication | 1024 | 0.901 | 0.898 | 0.900 | 0.900 | — | 2387.0 GFLOPS | PASS |

- **GPU model used:** NVIDIA RTX 4500 Ada Generation
- **Compute capability:** `8.9`
- **Average speedup (coalesced over uncoalesced transpose, `N = 4096`):** `1.97x` (per run: `1.97x`, `1.96x`, `1.98x`)

### Reduced Sizes (`./exp6 2048 512`)

| Kernel | Matrix Size (`N`) | Time (ms) | Speedup | Throughput | Result |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Transpose: Uncoalesced | 2048 | 0.177 | `1.00x` (baseline) | 190.1 GB/s | PASS |
| Transpose: Coalesced | 2048 | 0.028 | **`6.30x`** | 1198.1 GB/s | PASS |
| Naive Matrix Multiplication | 512 | 0.122 | — | 2199.3 GFLOPS | PASS |

---

## 7. Analysis & Discussion

- **Why the coalesced transpose wins (`N = 4096`):** In `transposeNaive`, each warp reads 32 contiguous floats from a row but writes 32 floats separated by stride `N = 4096`, splitting the store into many global-memory transactions. Using a shared-memory tile (`32 × 33`) lets both global reads and global writes remain coalesced, nearly doubling effective bandwidth from **184.2 GB/s** to **362.3 GB/s** (**`1.97x`** average speedup).
- **Effect of matrix size & L2 cache (`N = 2048`):** At `N = 4096`, each `float` matrix occupies `64 MB` (`128 MB` for input + output), exceeding on-chip cache capacity so performance is governed by DRAM bandwidth. At `N = 2048`, each matrix is only `16 MB` (`32 MB` total), which benefits heavily from the GPU's L2 cache—pushing coalesced transpose throughput to **1198.1 GB/s** (**`6.30x`** speedup) while the uncoalesced kernel stays stalled at **190.1 GB/s** due to strided writes.
- **Role of shared-memory padding (`TILE + 1`):** Without the extra column in `__shared__ float tile[TILE][TILE + 1]`, reading a column during the write phase causes threads in a warp to map to the same shared-memory bank (bank conflicts). Padding shifts each row by one element so accesses spread across distinct banks.
- **Naive matrix multiplication baseline:** Across `N = 1024`, the naive kernel achieves **2387.0 GFLOPS** (and **2199.3 GFLOPS** for `N = 512`). Because each of the `N²` threads performs `2N` global memory reads for `2N` floating-point ops (`~1` load per FLOP) with zero data reuse, the kernel remains heavily memory-bound compared to peak GPU compute. Shared-memory tiling is the standard next optimization.
- **Reliable GPU timing:** CUDA events measure time directly on the device timeline. Combining a warm-up launch with averaging across multiple repeats (20 for transpose, 5 for matmul) eliminates launch overhead and cold-start noise.

---

## 8. Conclusion

All kernels passed CPU reference verification (`PASS`). The experiment confirms that memory access patterns dramatically impact performance for the exact same volume of data movement: coalesced global memory access via a padded shared-memory tile achieved a **`1.97x`** average speedup at `N = 4096` (**362.3 GB/s** vs. **184.2 GB/s**) and **`6.30x`** at `N = 2048` (**1198.1 GB/s** vs. **190.1 GB/s**). Meanwhile, the naive matrix multiplication remained memory-bound due to lack of data reuse in shared memory.

---

## 9. Troubleshooting Reference

| Problem | Likely Cause / Fix |
| :--- | :--- |
| `nvcc: command not found` | Install CUDA Toolkit and add it to `PATH` (use x64 Developer prompt on Windows or a GPU runtime on Colab). |
| `no CUDA-capable device is detected` | Missing GPU or driver; verify with `nvidia-smi`. |
| Result shows `FAIL` | Check index expressions (especially swapped block indices in `transposeCoalesced`) and bounds checks. |
| Very small speedup | Matrix size too small; use `N = 4096` or larger so memory bandwidth dominates. |
| Out of memory | Reduce matrix dimensions (e.g., `./exp6 2048 512`). |
