/* File:     ex6_6.cu
 * Student:  Tyler Balota
 *
 * Purpose:  CS 4373/6373 HW6, Exercise 6.6.  Butterfly-structured warp
 *           sum with __shfl_xor_sync.  Every lane of each warp must end
 *           up with the full warp sum.
 *
 * Compile:  make ex6_6
 * Run:      ./ex6_6 <blocks> <threads_per_block>
 *              threads_per_block must be a positive multiple of 32
 *              (at most 1024)
 *
 * Input:    none (x[i] = i for every global thread index i)
 * Output:   see "Required output format" in the instructions.  The last
 *           line must be exactly "Result        : PASSED" or
 *           "Result        : FAILED".
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define FULL_MASK      0xffffffffu
#define MAX_MISMATCHES 10
#define MAX_TH_PER_BLK 1024

/* Exit with a message if a CUDA runtime call fails.
 * Usage:  CHECK(cudaMallocManaged(&x, n*sizeof(float)));           */
#define CHECK(call)                                                     \
   do {                                                                 \
      cudaError_t err_ = (call);                                        \
      if (err_ != cudaSuccess) {                                        \
         fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                 __FILE__, __LINE__, cudaGetErrorString(err_));         \
         exit(EXIT_FAILURE);                                            \
      }                                                                 \
   } while (0)

/*-------------------------------------------------------------------
 * Function:  Butterfly_sum
 * Purpose:   Butterfly-structured sum of var across the 32 lanes of a
 *            warp, returning the full sum on EVERY lane.
 *
 */
__device__ float Butterfly_sum(float var) {
   for (int lanemask = 16; lanemask >= 1; lanemask/=2) {
      var += __shfl_xor_sync(FULL_MASK, var, lanemask);
   }

   return var;
}  /* Butterfly_sum */

/*-------------------------------------------------------------------
 * Kernel:    Butterfly_kernel
 * Purpose:   Each thread loads x[i] (i = its global index), calls
 *            Butterfly_sum, and stores the result in sums[i].
 */
__global__ void Butterfly_kernel(const float x[], float sums[], int n) {
   if (const long i = threadIdx.x + blockDim.x*blockIdx.x; i < n) {
      sums[i] = Butterfly_sum(x[i]);
   }
}  /* Butterfly_kernel */

/*-------------------------------------------------------------------*/
static void Usage(const char prog[]) {
   fprintf(stderr, "usage: %s <blocks> <threads_per_block>\n", prog);
   fprintf(stderr, "   threads_per_block must be a positive multiple"
                   " of 32, at most %d\n", MAX_TH_PER_BLK);
   exit(EXIT_FAILURE);
}  /* Usage */

/*-------------------------------------------------------------------*/
int main(int argc, char* argv[]) {
   if (argc != 3) Usage(argv[0]);
   int blk_ct     = static_cast<int>(strtol(argv[1], nullptr, 10));
   int th_per_blk = static_cast<int>(strtol(argv[2], nullptr, 10));

   if (blk_ct <= 0 || th_per_blk%32 !=0 || th_per_blk > MAX_TH_PER_BLK || th_per_blk <= 0) {
      Usage(argv[0]);
   }

   int n = blk_ct*th_per_blk;
   int warp_ct = n/32;

   float *x = nullptr;
   float *sums = nullptr;
   CHECK(cudaMallocManaged(&x, n*sizeof(float)));
   CHECK(cudaMallocManaged(&sums, n*sizeof(float)));

   for (long i = 0; i < n; i++) {
      x[i] = static_cast<float>(i);
      sums[i] = 0;
   }


   Butterfly_kernel<<<blk_ct, th_per_blk>>>(x, sums, n);

   CHECK(cudaDeviceSynchronize());

   bool mismatch0 = false;
   int mismatchCount = 0;

   for (int w = 0; w < warp_ct; w++) {
      float sum = 0;
      for (int i = 0; i < 32; i++) {
         sum += x[w*32 + i];
      }
      for (int i = 0; i < 32; i++) {
         if (sum != sums[w*32 + i] && mismatchCount < 10) {
            if (w == 0) {
               mismatch0 = true;
            }
            mismatchCount ++;
            printf("Warp %d lane %d : got %.0f, expected %.0f\n", w, i, sums[w*32+i], sum);
         }
      }
   }

   printf("Warps checked : %d\n", warp_ct);
   printf("Lanes checked : %d\n", n);
   printf("Warp 0 sum    : %.0f (%s)\n", sums[0], mismatch0 ? "MISMATCH" : "all 32 lanes");
   printf("RESULT        : %s\n", mismatchCount > 0 ? "FAILED" : "PASSED");

   CHECK(cudaFree(x));
   CHECK(cudaFree(sums));

   return EXIT_SUCCESS;
}  /* main */
