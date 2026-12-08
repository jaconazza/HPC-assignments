# HPC Assignments: Team 6

This GitHub repo contains the assignments of **Team 6** for the **HPC course at Unimore 2026/2027**.

## Repository structure

```text
├── Cuda
│   ├── implementation-Pin-Pag-UVM
│   │   ├── Makefile
│   │   ├── Makefile.dep
│   │   ├── README.md
│   │   ├── lu.c
│   │   ├── lu.h
│   │   ├── lu_cuda_paged.cu
│   │   ├── lu_cuda_paged_check.cu
│   │   ├── lu_cuda_pinned.cu
│   │   ├── lu_cuda_pinned_check.cu
│   │   ├── lu_cuda_uvm.cu
│   │   └── lu_cuda_uvm_check.cu
│   ├── lu
│   │   ├── Makefile
│   │   ├── README.md
│   │   ├── benchmarks
│   │   │   └── cuda_bench.sh
│   │   ├── docs
│   │   │   └── double_tiling.md
│   │   ├── lu.h
│   │   ├── lu_classic.cu
│   │   ├── lu_optimized.cu
│   │   ├── lu_shared.cu
│   │   ├── lu_transpose.cu
│   │   ├── presentation
│   │   └── results/
│   └── utilities/
├── OpenMP
│   ├── dataset_specs.md
│   ├── linear-algebra
│   │   └── solvers
│   │       └── lu
│   │           ├── Makefile
│   │           ├── Makefile.dep
│   │           ├── README.md
│   │           ├── benchmarks
│   │           │   ├── lu_v2_steps.c
│   │           │   ├── perf_valgrind.sh
│   │           │   └── tiled_benchmark.sh
│   │           ├── docs
│   │           │   ├── Plots/
│   │           │   ├── direct_optimization_analysis.md
│   │           │   └── tiled_version_analysis.md
│   │           ├── lu.c
│   │           ├── lu.h
│   │           ├── lu_optimized.c
│   │           ├── lu_v3.c
│   │           ├── lu_v4.c
│   │           ├── presentation/
│   │           └── results/
│   └── utilities/
├── README.md
└── common
    ├── c.mk
    ├── polybench.c
    ├── polybench.h
    └── polybenchUtilFuncts.h
```
where:

- **`OpenMP/`**: assignment on the LU decomposition in OpenMP (source code and analysis)
- **`common/`**: PolyBench, used to measure the execution time and for part of the profiling operations

## Contributors

- Nardone Massimiliano
- Nazzaro Jacopo
- Vecchio Ester
