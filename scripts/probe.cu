// Can run while Python is being set up. Tests one image-token QKV projection, not full NFE.
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define OK(x) do { int code = int(x); if (code != 0) { \
  fprintf(stderr, "%s failed (%d)\n", #x, code); exit(1); } } while (0)

template<class T> __global__ void init(T *p, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = T(1.f/32);
}
template<class T> void test(int gpu, cudaDataType_t ty, const char* label) {
    constexpr int m = 2*4096, k = 1536, n = 3*k, count = 100;
    OK(cudaSetDevice(gpu));
    cublasHandle_t h;
    OK(cublasCreate(&h));
    T *a, *b, *c;
    OK(cudaMalloc(&a, m*k*sizeof(T)));
    OK(cudaMalloc(&b, k*n*sizeof(T)));
    OK(cudaMalloc(&c, m*n*sizeof(T)));
    init<<<m*k/256,256>>>(a,m*k);
    init<<<k*n/256,256>>>(b,k*n);
    OK(cudaGetLastError());
    const float one=1, zero=0;
    auto gemm=[&] {
        OK(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,
            a,ty,m,b,ty,k,&zero,c,ty,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    };
    cudaEvent_t t1,t2;
    OK(cudaEventCreate(&t1));
    OK(cudaEventCreate(&t2));
    for(int i=0;i<20;i++) gemm();
    OK(cudaEventRecord(t1));
    for(int i=0;i<count;i++) gemm();
    OK(cudaEventRecord(t2));
    OK(cudaEventSynchronize(t2));
    float time;
    OK(cudaEventElapsedTime(&time,t1,t2));
    T value;
    OK(cudaMemcpy(&value,c,sizeof(T),cudaMemcpyDeviceToHost));
    if(float(value) != 1.5f) exit(2);
    printf("%d,%s,%d,%d,%d,%.5f,%.3f,%.1f\n",gpu,label,m,k,n,
           time/count,2.*m*k*n*count/(time*1e9),float(value));
    OK(cudaEventDestroy(t1)); OK(cudaEventDestroy(t2));
    OK(cudaFree(a)); OK(cudaFree(b)); OK(cudaFree(c)); OK(cublasDestroy(h));
}
int main() {
    int count=0;
    OK(cudaGetDeviceCount(&count));
    puts("visible_gpu,precision,m,k,n,ms,tflops,first_element");
    for(int gpu=0;gpu<count;gpu++) {
        test<__half>(gpu,CUDA_R_16F,"fp16");
        test<__nv_bfloat16>(gpu,CUDA_R_16BF,"bf16");
    }
}
