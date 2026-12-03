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
        fprintf(stderr,                                      \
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
static int load_array(int n,
                      const char *filename,
                      DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
  FILE *file;
  int i, j;
  int32_t value;

  file = fopen(filename, "rb");

  if (file == NULL)
  {
    fprintf(stderr, "Errore apertura file: %s\n", filename);
    return -1;
  }

  for (i = 0; i < n; i++)
  {
    for (j = 0; j < n; j++)
    {
      if (fread(&value, sizeof(int32_t), 1, file) != 1)
      {
        fprintf(stderr, "Errore lettura matrice: %s\n", filename);
        fclose(file);
        return -1;
      }

      A[i][j] = (DATA_TYPE)value;
    }
  }

  /* Check that the file does not contain additional data. */
  if (fgetc(file) != EOF)
  {
    fprintf(stderr, "Dimensione del file non corretta: %s\n", filename);
    fclose(file);
    return -1;
  }

  fclose(file);

  return 0;
}


/* DCE code. Must scan the entire live-out data.
   Can be used also to check the correctness of the output. */
static void print_array(int n,
                        DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
  int i, j;
  int invalid = 0;

  for (i = 0; i < n; i++)
  {
    for (j = 0; j < n; j++)
    {
      if (!isfinite(A[i][j]))
        invalid++;
    }
  }

  printf("Dimensione matrice: %d x %d\n", n, n);
  printf("Valori NaN/Inf: %d\n", invalid);

  if (invalid == 0)
    printf("Verifica superata: tutti i valori sono finiti.\n");
  else
    printf("Verifica fallita: presenti valori non validi.\n");
}

__global__ void cuda_normalize(DATA_TYPE *A, int n, int k)
{
    int j = k + 1 +
            blockIdx.x * blockDim.x +
            threadIdx.x;

    if (j < n)
    {
        A[k * n + j] = A[k * n + j] / A[k * n + k];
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
static void kernel_lu(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
    DATA_TYPE *d_A;

    size_t bytes = (size_t)n * n * sizeof(DATA_TYPE);

    // 1. Allocate GPU memory
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));

    // 2. Copy matrix from CPU to GPU
    CUDA_CHECK(cudaMemcpy(
        d_A,
        &A[0][0],
        bytes,
        cudaMemcpyHostToDevice
    ));

    // 3. CUDA configuration
    int norm_threads = 256;

    dim3 block(16, 16);

    // 4. LU decomposition
    for (int k = 0; k < _PB_N - 1; k++)
    {
        int remaining = _PB_N - k - 1;

        // Normalize pivot row
        int norm_blocks =
            (remaining + norm_threads - 1) / norm_threads;

        cuda_normalize<<<norm_blocks, norm_threads>>>(
            d_A, n, k
        );

        CUDA_CHECK(cudaGetLastError());

        // Update trailing submatrix
        dim3 grid(
            (remaining + block.x - 1) / block.x,
            (remaining + block.y - 1) / block.y
        );

        cuda_update<<<grid, block>>>(
            d_A, n, k
        );

        CUDA_CHECK(cudaGetLastError());
    }

    // 5. Wait for GPU completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 6. Copy result from GPU to CPU
    CUDA_CHECK(cudaMemcpy(
        &A[0][0],
        d_A,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    // 7. Free GPU memory
    CUDA_CHECK(cudaFree(d_A));
}

static int verify_lu(
    int n,
    const DATA_TYPE *A_original,
    DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double reconstructed = 0.0;

            int limit = (i < j) ? i : j;

            for (int k = 0; k <= limit; k++)
            {
                double L = A[i][k];

                double U;

                if (k == j)
                    U = 1.0;
                else
                    U = A[k][j];

                reconstructed += L * U;
            }

            double original =
                A_original[(size_t)i * n + j];

            double abs_error =
                fabs(reconstructed - original);

            double rel_error =
                abs_error / fmax(1.0, fabs(original));
            if (!isfinite(reconstructed) ||
                !isfinite(abs_error) ||
                !isfinite(rel_error))
            {
                printf("ERRORE: valore non finito in posizione (%d, %d)\n",
                       i, j);
            
                return -1;
            }
            if (abs_error > max_abs_error)
                max_abs_error = abs_error;

            if (rel_error > max_rel_error)
                max_rel_error = rel_error;
        }
    }

    printf("\n--- VERIFICA MATEMATICA LU ---\n");

    printf("Errore massimo assoluto: %.12e\n",
           max_abs_error);

    printf("Errore relativo:         %.12e\n",
           max_rel_error);

    if (max_rel_error < 1e-10)
    {
        printf("RISULTATO: VERIFICA SUPERATA\n");
        return 0;
    }

    printf("RISULTATO: VERIFICA FALLITA\n");
    return -1;
}

int main(int argc, char **argv)
{
  /* Retrieve problem size. */
  int n = N;

  /* Variable declaration/allocation. */
  POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, N, N, n, n);


  /* Load array(s) from file. */
  const char *filename = get_matrix_filename(n);

  if (filename == NULL)
  {
    fprintf(stderr, "Dataset non riconosciuto: %d\n", n);
    POLYBENCH_FREE_ARRAY(A);
    return EXIT_FAILURE;
  }

  printf("Caricamento matrice: %s\n", filename);

  if (load_array(n, filename, POLYBENCH_ARRAY(A)) != 0)
  {
    POLYBENCH_FREE_ARRAY(A);
    return EXIT_FAILURE;
  }

  DATA_TYPE *A_original =
    (DATA_TYPE *)malloc((size_t)n * n * sizeof(DATA_TYPE));

  if (A_original == NULL)
  {
      fprintf(stderr, "Errore allocazione matrice originale\n");
      POLYBENCH_FREE_ARRAY(A);
      return EXIT_FAILURE;
  }
  
  memcpy(A_original, &A[0][0],
         (size_t)n * n * sizeof(DATA_TYPE));
         
  /* Start timer. */
  polybench_start_instruments;

  /* Run kernel. */
  kernel_lu(n, POLYBENCH_ARRAY(A));


  /* Stop and print timer. */
  polybench_stop_instruments;
  polybench_print_instruments;
  
  int verification = verify_lu(
    n,
    A_original,
    POLYBENCH_ARRAY(A)
    );

  free(A_original);
  
  /* Prevent dead-code elimination. All live-out data must be printed
     by the function call in argument. */  
  polybench_prevent_dce(print_array(n, POLYBENCH_ARRAY(A)));

  /* Be clean. */
  POLYBENCH_FREE_ARRAY(A);

  return verification == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}