# CPU–GPU Parallel Analyzer

A C++/CUDA project that compares CPU and GPU implementations of
parallel reduction and prefix scan.

## Features
- CPU reduction (sum)
- GPU reduction using shared memory
- Warp-level optimized reduction
- CPU prefix scan
- GPU prefix scan (Blelloch algorithm)
- Benchmarking CPU vs GPU performance

## Tech Stack
- C++
- CUDA
- CMake

## Motivation
Built to understand how parallel algorithms map to GPU hardware,
focusing on memory hierarchy, synchronization, and execution models.
