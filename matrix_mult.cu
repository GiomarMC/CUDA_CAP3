#include <stdio.h>
#include <cuda_runtime.h>

#define IDX2C(i, j, N) ((i) * (N) + (j))

/*
 * Kernel CUDA:
 * Un hilo calcula un elemento del vector A
 */
__global__ void matVecMul(float *A, float *B, float *C, int N)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N)
    {
        float sum = 0.0f;
        for (int j = 0; j < N; j++)
        {
            sum += B[IDX2C(row, j, N)] * C[j];
        }
        A[row] = sum;
    }
}

/*
 * Host stub function
 */
void matVecMulHost(float *h_A, float *h_B, float *h_C, int N)
{
    float *d_A, *d_B, *d_C;
    size_t sizeMatrix = N * N * sizeof(float);
    size_t sizeVector = N * sizeof(float);

    cudaMalloc((void**)&d_A, sizeVector);
    cudaMalloc((void**)&d_B, sizeMatrix);
    cudaMalloc((void**)&d_C, sizeVector);

    cudaMemcpy(d_B, h_B, sizeMatrix, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, sizeVector, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    matVecMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaMemcpy(h_A, d_A, sizeVector, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

int main() {
    int N = 4;

    float B[N * N];
    float C[N];
    float A[N];

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            B[IDX2C(i, j, N)] = 1.0f;
        }
    }

    for (int i = 0; i < N; i++)
    {
        C[i] = 1.0f;
    }


    matVecMulHost(A, B, C, N);

    printf("Resultado A:\n");
    for (int i = 0; i < N; i++)
    {
        printf("A[%d] = %f\n", i, A[i]);
    }

    return 0;
}
