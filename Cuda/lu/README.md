# LU decomposition in CUDA

This folder contains the implementation, analysis and results of the optimization of the **LU decomposition using `CUDA`**.

## Contents

- **Source code** of the different optimized versions (direct and tiled)
- **Results** in the [`results`](results/) folder
- **Plots** of the speedup comparison in the [`plot_final_analysis`](plot_final_analysis/) folder
- **Documentation** for both the direct and the tiled optimization in [`docs`](docs/) folder
- **Presentation** of the work (`.pdf` and `.pptx`) in [`presentation`](presentation/) folder
- **Benchmarks** scripts for fast profiling [`benchmarks`](benchmarks/) folder

## Build

To build the project, use the following command:

```bash
make EXERCISE=<program>.cu EXT_CFLAGS="-D<dataset>_DATASET -DVERIFY -DPOLYBENCH_TIME" clean run
```

To profile the result add the `profile` tag at the end of the make command.
