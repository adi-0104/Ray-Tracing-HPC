# Monte Carlo Ray Tracing

A parallel ray tracing simulation that renders a 3D sphere by casting 1 billion rays and accumulating light brightness onto a 2D grid. Built as part of an HPC course, progressively parallelized from serial C to multi-GPU using OpenMP, CUDA, and MPI+CUDA.

## What it does

Simulates light hitting a sphere by randomly sampling ray directions, checking intersections with a viewing window and the sphere, and computing Lambertian (diffuse) shading at each hit. The result is a brightness grid written to disk.

## Performance

| Implementation | Hardware | Time (float) |
|----------------|----------|-------------|
| Serial | 1 CPU core | 276.6s |
| OpenMP | 48 cores | 4.61s |
| CUDA | NVIDIA V100 | 0.61s |
| MPI + CUDA | 2× V100 | 0.29s |

~950× end-to-end speedup from serial to multi-GPU.

## Structure

```
milestone1/   serial C baseline
milestone2/   OpenMP + CUDA implementations
final/        optimized serial, OpenMP, CUDA, and MPI+CUDA
```

## Building

**Serial / OpenMP**
```bash
gcc -O3 -march=native -ffast-math -fopenmp raytrace.c -o raytrace -lm
```

**CUDA**
```bash
nvcc -O3 --use_fast_math raytrace_cuda.cu -o raytrace_cuda
```

**MPI + CUDA**
```bash
nvcc -O3 --use_fast_math raytrace_mpi.cu -o raytrace_mpi -lmpi
```

## Usage

```bash
./raytrace <nrays> <ngrid>
./raytrace_cuda <nrays> <ngrid> <nblocks> <threads_per_block>
mpirun -np 2 ./raytrace_mpi <nrays> <ngrid> <nblocks> <threads_per_block>
```

Output is a binary file (e.g. `grid-cuda-float-1000.bin`) that can be visualized as a heatmap.
