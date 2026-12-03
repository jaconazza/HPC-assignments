#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <math.h>

#include <cuda_runtime.h>

/* Include polybench common header. */ 
extern "C" {
    #include <polybench.h>
}
/* Include benchmark-specific header. */
/* Default data type is double, default size is 1024. */
#include "lu.h"

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr,                                       \
                "CUDA error %s:%d: %s\n",                     \
                __FILE__, __LINE__,                           \
                cudaGetErrorString(err));                     \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

/* Select matrix file according to the dataset size. */
static const char *get_matrix_filename(int n)
{
  switch (n)
  {
    case 32:
      return "matrix_mini.bin";

    case 128:
      return "matrix_small.bin";

    case 1024:
      return "matrix_medium.bin";

    case 2000:
      return "matrix_large.bin";

    case 4000:
      return "matrix_extralarge.bin";

    default:
      return NULL;
  }
}


/* Load array from binary file. */
static int load_array(
    int n,
    const char *filename,
    DATA_TYPE *A)
{
    FILE *file;
    int i, j;
    int32_t value;

    file = fopen(filename, "rb");

    if (file == NULL)
    {
        fprintf(stderr,
                "Errore apertura file: %s\n",
                filename);

        return -1;
    }

    for (i = 0; i < n; i++)
    {
        for (j = 0; j < n; j++)
        {
            if (fread(&value, sizeof(int32_t), 1, file) != 1)
            {
                fprintf(stderr,
                        "Errore lettura matrice\n");

                fclose(file);
                return -1;
            }

            A[(size_t)i * n + j] = (DATA_TYPE)value;
        }
    }

    fclose(file);

    return 0;
}

/* DCE code. Must scan the entire live-out data.
   Can be used also to check the correctness of the output. */
static void print_array(int n, DATA_TYPE *A)
{
    int i, j;
    int invalid = 0;

    for (i = 0; i < n; i++)
    {
        for (j = 0; j < n; j++)
        {
            if (!isfinite(A[(size_t)i * n + j]))
            {
                invalid++;
            }
        }
    }

    printf("Dimensione matrice: %d x %d\n", n, n);
    printf("Valori NaN/Inf: %d\n", invalid);

    if (invalid == 0)
    {
        printf("Verifica superata: tutti i valori sono finiti.\n");
    }
    else
    {
        printf("Verifica fallita: presenti valori non validi.\n");
    }
}

__global__ void cuda_normalize(DATA_TYPE *A, int n, int k)
{
    int j = k + 1 +
            blockIdx.x * blockDim.x +
            threadIdx.x;

    if (j < n)
    {
        A[k * n + j] =
            A[k * n + j] / A[k * n + k];
    }
}

__global__ void cuda_update(DATA_TYPE *A, int n, int k)
{
    int j = k + 1 +
            blockIdx.x * blockDim.x +
            threadIdx.x;

    int i = k + 1 +
            blockIdx.y * blockDim.y +
            threadIdx.y;

    if (i < n && j < n)
    {
        A[i * n + j] =
            A[i * n + j] -
            A[i * n + k] * A[k * n + j];
    }
}

/* Main computational kernel. The whole function will be timed,
   including the call and return. */
static void kernel_lu(int n, DATA_TYPE *A)
{
    DATA_TYPE *d_A = NULL;

    size_t bytes =
        (size_t)n * n * sizeof(DATA_TYPE);

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));

    CUDA_CHECK(cudaMemcpy(
        d_A,
        A,
        bytes,
        cudaMemcpyHostToDevice
    ));

    int norm_threads = 256;

    dim3 block(16, 16);


    CUDA_CHECK(cudaEventRecord(start));

    for (int k = 0; k < n - 1; k++)
    {
        int remaining = n - k - 1;


        int norm_blocks =
            (remaining + norm_threads - 1)
            / norm_threads;

        cuda_normalize<<<norm_blocks, norm_threads>>>(
            d_A, n, k
        );

        CUDA_CHECK(cudaGetLastError());


        dim3 grid(
            (remaining + block.x - 1) / block.x,
            (remaining + block.y - 1) / block.y
        );

        cuda_update<<<grid, block>>>(
            d_A, n, k
        );

        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &gpu_ms,
        start,
        stop
    ));

    printf(
        "GPU Kernel Sequence Time: %.6f s\n",
        gpu_ms / 1000.0f
    );

    CUDA_CHECK(cudaDeviceSynchronize());


    CUDA_CHECK(cudaMemcpy(
        A,
        d_A,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaFree(d_A));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

int main(int argc, char **argv)
{
    /* Retrieve problem size. */
    int n = N;

    /* Managed Memory allocation. */
    DATA_TYPE *A = NULL;

    size_t bytes =
        (size_t)n * n * sizeof(DATA_TYPE);

    /* Select dataset. */
    const char *filename =
        get_matrix_filename(n);

    if (filename == NULL)
    {
        fprintf(
            stderr,
            "Dataset non supportato: N=%d\n",
            n
        );

        return EXIT_FAILURE;
    }

    CUDA_CHECK(cudaMallocHost(
        (void**)&A,
        bytes
    ));

    printf(
        "Caricamento matrice: %s\n",
        filename
    );

    if (load_array(n, filename, A) != 0)
    {
        CUDA_CHECK(cudaFreeHost(A));

        return EXIT_FAILURE;
    }

    /* Start timer. */
    polybench_start_instruments;

    /* Execute LU decomposition on GPU. */
    kernel_lu(n, A);


    /* Stop and print timer. */
    polybench_stop_instruments;
    polybench_print_instruments;

    /* Check output when enabled by PolyBench. */
    polybench_prevent_dce(
        print_array(n, A)
    );
    
    /* Free managed memory. */
    CUDA_CHECK(cudaFreeHost(A));

    return EXIT_SUCCESS;
}