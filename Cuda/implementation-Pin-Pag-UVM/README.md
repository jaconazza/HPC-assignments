# CUDA paged, pinned, UVM confrontation folder

This part of the project was about the implementation of the paged, pinned and UVM methods.

Three CUDA files are present

cuda_paged

cuda_pinned

cuda_UVM

in the results folder the performance on all datasets of these files is present:

perf for the end to end execution time 
nvprof for the CUDA kernel execution times, memory transfer and CUDA API activity

example of compilation
/usr/local/cuda/bin/nvcc \
    -O2 -g \
    -arch=sm_53 \
    -D{DATASET}_DATASET \
    -DPOLYBENCH_TIME \
    -I. -I../utilities \
    lu_cuda_{version}.cu \
    polybench_cuda.o \
    -o lu_cuda_{version}_{dataset}e


perf example

perf stat -r 5 \
    -o results/{version}/timing/{dataset}_perf.txt \
    ./lu_cuda_{version}_{dataset} > /dev/null

nvprof example

sudo /usr/local/cuda/bin/nvprof \
    ./lu_cuda_{version}_{dataset} \
    > results/{version}/profiling/{dataset}_nvprof.txt 2>&1
