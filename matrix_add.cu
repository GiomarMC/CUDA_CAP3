#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(err) \
    if (err != cudaSuccess) { \
        printf("Error CUDA: %s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    }

/* =====================================================
   KERNEL 1: UN HILO POR ELEMENTO
   ===================================================== */
__global__ void matrixAddElement(float* C, float* A, float* B, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N)
    {
        int idx = row * N + col;
        C[idx] = A[idx] + B[idx];
    }
}

/* =====================================================
   KERNEL 2: UN HILO POR FILA
   ===================================================== */
__global__ void matrixAddRow(float* C, float* A, float* B, int N)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N)
    {
        for (int col = 0; col < N; col++)
        {
            int idx = row * N + col;
            C[idx] = A[idx] + B[idx];
        }
    }
}

/* =====================================================
   KERNEL 3: UN HILO POR COLUMNA
   ===================================================== */
__global__ void matrixAddColumn(float* C, float* A, float* B, int N)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < N)
    {
        for (int row = 0; row < N; row++)
        {
            int idx = row * N + col;
            C[idx] = A[idx] + B[idx];
        }
    }
}

/* =====================================================
   HOST STUB FUNCTION
   ===================================================== */
void matrixAddHost(float* h_C, float* h_A, float* h_B, int N, int mode)
{
    int size = N * N * sizeof(float);
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc((void**)&d_A, size));
    CUDA_CHECK(cudaMalloc((void**)&d_B, size));
    CUDA_CHECK(cudaMalloc((void**)&d_C, size));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));

    if (mode == 1)
    {
        // 1 hilo por elemento
        dim3 block(16, 16);
        dim3 grid((N + block.x - 1) / block.x,
                  (N + block.y - 1) / block.y);

        matrixAddElement<<<grid, block>>>(d_C, d_A, d_B, N);
    }
    else if (mode == 2)
    {
        // 1 hilo por fila
        int threads = 256;
        int blocks = (N + threads - 1) / threads;

        matrixAddRow<<<blocks, threads>>>(d_C, d_A, d_B, N);
    }
    else if (mode == 3)
    {
        int threads = 256;
        int blocks = (N + threads - 1) / threads;

        matrixAddColumn<<<blocks, threads>>>(d_C, d_A, d_B, N);
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}


int main()
{
    int N = 4;
    int size = N * N;

    float* A = (float*)malloc(size * sizeof(float));
    float* B = (float*)malloc(size * sizeof(float));
    float* C = (float*)malloc(size * sizeof(float));

    // Inicializar matrices
    for (int i = 0; i < size; i++)
    {
        A[i] = (float)i;
        B[i] = (float)(i * 2);
    }

    printf("Seleccione el tipo de kernel:\n");
    printf("1 - Un hilo por elemento\n");
    printf("2 - Un hilo por fila\n");
    printf("3 - Un hilo por columna\n");
    printf("Opcion: ");

    int mode;
    scanf("%d", &mode);

    matrixAddHost(C, A, B, N, mode);

    printf("\nResultado de la suma:\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%6.1f ", C[i * N + j]);
        }
        printf("\n");
    }

    free(A);
    free(B);
    free(C);

    return 0;
}