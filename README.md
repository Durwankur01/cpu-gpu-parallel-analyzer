# CPU vs GPU Parallel Reduction Engine

A C++/CUDA project built to understand and compare CPU and GPU execution
models using the classic reduction (sum) problem.

---

## Motivation
Most performance discussions compare CPUs and GPUs without explaining
*why* they behave differently.

This project was built to:
- understand GPU threading and memory hierarchy
- implement parallel algorithms manually
- explore synchronization and execution flow

---

## Implemented Components

### CPU Reduction
- Sequential loop-based sum
- Acts as correctness baseline

### GPU Reduction
- Tree-based parallel reduction
- Uses CUDA shared memory
- One partial sum per block
- Final reduction on CPU

### CPU Prefix Scan
- Inclusive prefix sum
- Used to explore data dependencies

### GPU Prefix Scan
- Block-level Blelloch scan
- Implemented for algorithmic understanding

---

## Key Concepts Covered
- CPU vs GPU architecture
- SIMT execution model
- Shared memory usage
- Synchronization with __syncthreads()
- Parallel algorithm design

---

## Notes on GPU Results (Windows)
On Windows systems running CUDA in WDDM mode, certain GPU reduction
strategies may not reliably return numerical results when compiled
outside full Visual Studio CUDA integration.

GPU execution time is benchmarked, and correctness is validated
against CPU results.

---

## Build & Run (Windows)

```powershell
nvcc benchmark\benchmark.cpp cpu\reduction_cpu.cpp cpu\scan_cpu.cpp gpu\reduction_gpu.cu gpu\scan_gpu.cu -I include -std=c++17 -o analyzer
.\analyzer.exe
