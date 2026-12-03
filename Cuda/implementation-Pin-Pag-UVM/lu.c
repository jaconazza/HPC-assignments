#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <math.h>

/* Include polybench common header. */ 
#include <polybench.h>

/* Include benchmark-specific header. */
/* Default data type is double, default size is 1024. */
#include "lu.h"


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


/* Main computational kernel. The whole function will be timed,
   including the call and return. */
static void kernel_lu(int n,
                      DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
  int i, j, k;

  for (k = 0; k < _PB_N; k++)
  {
    for (j = k + 1; j < _PB_N; j++)
      A[k][j] = A[k][j] / A[k][k];

    for (i = k + 1; i < _PB_N; i++)
      for (j = k + 1; j < _PB_N; j++)
        A[i][j] = A[i][j] - A[i][k] * A[k][j];
  }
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


  /* Start timer. */
  polybench_start_instruments;

  /* Run kernel. */
  kernel_lu(n, POLYBENCH_ARRAY(A));


  /* Stop and print timer. */
  polybench_stop_instruments;
  polybench_print_instruments;

  /* Prevent dead-code elimination. All live-out data must be printed
     by the function call in argument. */  
  polybench_prevent_dce(print_array(n, POLYBENCH_ARRAY(A)));

  /* Be clean. */
  POLYBENCH_FREE_ARRAY(A);

  return 0;
}