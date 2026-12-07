/* File:     ex6_9.cu
 * Course:   CS 4373/6373 - High Performance Computing
 * Exercise: 6.9 (parts a and b) - Warp Sum Micro-Optimizations
 *
 * Purpose:  Starting from the warp-shuffle trapezoidal rule
 *           (cuda_trap3a.cu / Section 6.13), apply two targeted
 *           micro-optimizations to Warp_sum and measure the effect.
 *
 *   Part (a): Replace the runtime variable warpSize/2 with a
 *             compile-time macro WARPSZ_DIV_2 so the compiler knows
 *             the loop trip count at compile time.
 *
 *   Part (b): Replace integer division  diff = diff/2  with an
 *             unsigned right-shift  diff >>= 1  (integer division
 *             is expensive; right-shift on unsigned integers is
 *             defined and cheap).
 *
 * Build all four variants with:
 *   make ex6_9
 *
 * Or individually:
 *   nvcc -arch=sm_XX -DVERSION=0 -o ex6_9_base ex6_9.cu   (baseline)
 *   nvcc -arch=sm_XX -DVERSION=1 -o ex6_9_a   ex6_9.cu   (part a)
 *   nvcc -arch=sm_XX -DVERSION=2 -o ex6_9_b   ex6_9.cu   (part b)
 *   nvcc -arch=sm_XX -DVERSION=3 -o ex6_9_ab  ex6_9.cu   (a+b)
 *
 * Run (same args for all variants):
 *   ./ex6_9_base 1048576 -3 3 1024 1024
 *   ./ex6_9_a    1048576 -3 3 1024 1024
 *   ./ex6_9_b    1048576 -3 3 1024 1024
 *   ./ex6_9_ab   1048576 -3 3 1024 1024
 *
 * Notes:
 *   1. f(x) = x^2 + 1 is hardwired; exact integral on [-3,3] = 24.0.
 *   2. th_per_blk must be a multiple of 32.
 *   3. ITERS=50 timed runs; min/max/avg reported.
 *   4. See the discussion questions at the bottom of this file --
 *      answer them in your written report.
 *
 * IPP2 Exercise 6.9a and 6.9b (p. 367)
 */

#include <stdio.h>
#include <stdlib.h>
#include "timer.h"

#define ITERS        500
#define WARPSZ       32
#define MAX_BLKSZ    1024

/* Compile-time constant used in Part (a) */
#define WARPSZ_DIV_2 16

/* ------------------------------------------------------------------ */
__host__ __device__ float f(float x) { return x*x + 1.0f; }

/* ================================================================== */
/* VERSION 0 -- Baseline (Warp_sum from Pacheco Section 6.11.4)
 * Loop bound  : warpSize/2   (runtime variable)
 * Loop update : diff = diff/2 (signed integer division)
 * Note: diff is a signed int here, as in the text.  (cuda_trap3a.cu
 *       declares it unsigned, which already does part (b)'s change.) */
__device__ float Warp_sum_v0(float my_val) {
   unsigned mask   = 0xffffffff;
   float    result = my_val;
   for (int diff = warpSize/2; diff > 0; diff = diff/2)
      result += __shfl_down_sync(mask, result, diff);
   return result;
}

/* ================================================================== */
/* VERSION 1 -- Part (a): compile-time macro for loop bound */
__device__ float Warp_sum_v1(float my_val) {
   unsigned mask   = 0xffffffff;
   float    result = my_val;
   for (int diff = WARPSZ_DIV_2; diff > 0; diff = diff/2)
      result += __shfl_down_sync(mask, result, diff);
   return result;
}

/* ================================================================== */
/* VERSION 2 -- Part (b): unsigned right-shift loop update */
__device__ float Warp_sum_v2(float my_val) {
   unsigned mask   = 0xffffffff;
   float    result = my_val;
   for (unsigned int diff = warpSize/2; diff > 0; diff >>= 1)
      result += __shfl_down_sync(mask, result, diff);
   return result;
}

/* ================================================================== */
/* VERSION 3 -- Both (a) and (b) combined */
__device__ float Warp_sum_v3(float my_val) {
   unsigned mask   = 0xffffffff;
   float    result = my_val;
   for (unsigned int diff = WARPSZ_DIV_2; diff > 0; diff >>= 1)
      result += __shfl_down_sync(mask, result, diff);
   return result;
}

/* ================================================================== */
/* Dispatch: select version at compile time via -DVERSION=N        */
__device__ float Warp_sum(float my_val) {
#if   VERSION == 1
   return Warp_sum_v1(my_val);
#elif VERSION == 2
   return Warp_sum_v2(my_val);
#elif VERSION == 3
   return Warp_sum_v3(my_val);
#else
   return Warp_sum_v0(my_val);
#endif
}

/* ------------------------------------------------------------------ */
/* Kernel -- two-stage reduction; identical to cuda_trap3a.cu.
 * Do NOT modify this kernel.                                      */
__global__ void Dev_trap(
      const float a, const float b, const float h,
      const int n, float* trap_p) {
   __shared__ float warp_sum_arr[WARPSZ];
   int   my_i    = blockDim.x * blockIdx.x + threadIdx.x;
   int   my_warp = threadIdx.x / warpSize;
   int   my_lane = threadIdx.x % warpSize;
   float blk_result = 0.0f;

   float my_trap = 0.0f;
   if (0 < my_i && my_i < n) {
      float my_x = a + my_i * h;
      my_trap = f(my_x);
   }

   float my_result = Warp_sum(my_trap);
   if (my_lane == 0) warp_sum_arr[my_warp] = my_result;
   __syncthreads();

   if (my_warp == 0) {
      if (threadIdx.x >= blockDim.x / warpSize)
         warp_sum_arr[threadIdx.x] = 0.0f;
      float warp0_val = warp_sum_arr[threadIdx.x];
      blk_result = Warp_sum(warp0_val);
   }
   if (threadIdx.x == 0) atomicAdd(trap_p, blk_result);
}

/* ------------------------------------------------------------------ */
void Trap_wrapper(const float a, const float b, const int n,
      float* trap_p, const int blk_ct, const int th_per_blk) {
   *trap_p = 0.5f * (f(a) + f(b));
   float h = (b - a) / n;
   Dev_trap<<<blk_ct, th_per_blk>>>(a, b, h, n, trap_p);
   cudaDeviceSynchronize();
   *trap_p = h * (*trap_p);
}

/* ------------------------------------------------------------------ */
float Serial_trap(const float a, const float b, const int n) {
   float x, h = (b - a) / n;
   float trap = 0.5f * (f(a) + f(b));
   for (int i = 1; i <= n-1; i++) { x = a+i*h; trap += f(x); }
   return trap * h;
}

/* ------------------------------------------------------------------ */
void Update_stats(double e, double* mn, double* mx, double* tot) {
   if (e < *mn) *mn = e;
   if (e > *mx) *mx = e;
   *tot += e;
}

void Get_args(int argc, char* argv[],
      int* n_p, float* a_p, float* b_p,
      int* blk_ct_p, int* th_p) {
   if (argc != 6) {
      fprintf(stderr,
         "usage: %s <n> <a> <b> <blk_ct> <th_per_blk>\n", argv[0]);
      exit(1);
   }
   *n_p      = strtol(argv[1], NULL, 10);
   *a_p      = strtod(argv[2], NULL);
   *b_p      = strtod(argv[3], NULL);
   *blk_ct_p = strtol(argv[4], NULL, 10);
   *th_p     = strtol(argv[5], NULL, 10);
   if (*n_p > (long)(*blk_ct_p) * (*th_p)) {
      fprintf(stderr, "Error: blk_ct*th_per_blk must be >= n\n"); exit(1);
   }
   if (*th_p % WARPSZ != 0) {
      fprintf(stderr, "Error: th_per_blk must be multiple of 32\n"); exit(1);
   }
}

/* ------------------------------------------------------------------ */
int main(int argc, char* argv[]) {
   int   n, blk_ct, th_per_blk;
   float a, b;
   float *trap_p, strap;
   double start, finish;
   double dmin=1e9,dmax=0.0,dtot=0.0;
   double hmin=1e9,hmax=0.0,htot=0.0;

#ifndef VERSION
#define VERSION 0
#endif
   const char* vnames[] = {
      "v0  baseline    (warpSize/2, div/2)",
      "v1  part (a)    (WARPSZ_DIV_2, div/2)",
      "v2  part (b)    (warpSize/2, >>=1)",
      "v3  (a)+(b)     (WARPSZ_DIV_2, >>=1)"
   };
   printf("Warp_sum version: %s\n\n", vnames[VERSION]);

   Get_args(argc, argv, &n, &a, &b, &blk_ct, &th_per_blk);
   cudaMallocManaged(&trap_p, sizeof(float));

   for (int iter = 0; iter < ITERS; iter++) {
      GET_TIME(start);
      Trap_wrapper(a, b, n, trap_p, blk_ct, th_per_blk);
      GET_TIME(finish);
      Update_stats(finish-start, &dmin, &dmax, &dtot);

      GET_TIME(start);
      strap = Serial_trap(a, b, n);
      GET_TIME(finish);
      Update_stats(finish-start, &hmin, &hmax, &htot);
   }

   printf("n=%d  a=%.1f  b=%.1f  blk_ct=%d  th_per_blk=%d\n",
          n, a, b, blk_ct, th_per_blk);
   printf("CUDA   result : %e\n", *trap_p);
   printf("Serial result : %e\n", strap);
   printf("CUDA   times  : min=%e  max=%e  avg=%e s\n",
          dmin, dmax, dtot/ITERS);
   printf("Serial times  : min=%e  max=%e  avg=%e s\n",
          hmin, hmax, htot/ITERS);

   cudaFree(trap_p);
   return 0;
}

/*
 * ===================================================================
 * DISCUSSION QUESTIONS -- answer in your written report
 * ===================================================================
 *
 * Run all four variants with:
 *   n=1048576  a=-3  b=3  blk_ct=1024  th_per_blk=1024
 *
 * Q1. Record the avg GPU time for all four versions in a table.
 *
 * Q2. Part (a): Did using WARPSZ_DIV_2 improve performance?
 *     Why might a compile-time constant allow better optimization
 *     than a runtime variable, even when both equal 16?
 *
 * Q3. Part (b): Did replacing diff/2 with diff>>=1 improve
 *     performance?  Why must diff be declared unsigned for the
 *     right-shift to be well-defined in C?
 *
 * Q4. Are the improvements additive when both are combined (v3)?
 *
 * Q5. Are the CUDA numerical results identical across all four
 *     versions?  Should they be?
 * ===================================================================
 */
