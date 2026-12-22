// CUDA GPU Batch Evaluator for Demo 03 Unified Embodied Bridge (RTX PRO 6000 Blackwell sm_120)
// Allocates BridgeBrain pool in 96 GB global HBM/GDDR7 to avoid per-thread local stack overflow!
#include "bridge_env.hpp"
#include <cuda_runtime.h>
#include <cstdio>

__global__ void eval_bridge_kernel(bridge::BridgeBrain *brains, const float *dnas, int pop_size,
                                   int flags, int n_worlds, uint64_t base_seed, int capacity,
                                   int eval_mode, float *out_fit) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = pop_size * n_worlds;
  if (tid >= total) return;
  int p = tid / n_worlds;
  int w = tid % n_worlds;
  uint64_t seed = base_seed + uint64_t(w) * 1315423911ULL + 7ULL;
  bridge::BridgeMetrics m = bridge::evaluate_bridge_life_with_brain(
      brains[tid], dnas + p * streamdna::GENOME_FLOATS, flags, seed, capacity, false, eval_mode);
  out_fit[tid] = static_cast<float>(m.fitness);
}

extern "C" int eval_bridge_gpu(const float *h_dnas, int pop_size, int flags,
                               int n_worlds, uint64_t base_seed, int capacity,
                               int eval_mode, float *h_fit_mean) {
  static float *d_dnas = nullptr;
  static float *d_fit = nullptr;
  static bridge::BridgeBrain *d_brains = nullptr;
  static int cap_pop = 0, cap_tot = 0;

  int total = pop_size * n_worlds;
  if (pop_size > cap_pop) {
    if (d_dnas) cudaFree(d_dnas);
    cudaMalloc(&d_dnas, size_t(pop_size) * streamdna::GENOME_FLOATS * sizeof(float));
    cap_pop = pop_size;
  }
  if (total > cap_tot) {
    if (d_fit) cudaFree(d_fit);
    if (d_brains) cudaFree(d_brains);
    cudaMalloc(&d_fit, size_t(total) * sizeof(float));
    cudaMalloc(&d_brains, size_t(total) * sizeof(bridge::BridgeBrain));
    cudaDeviceSetLimit(cudaLimitStackSize, 16384);
    cap_tot = total;
  }

  cudaMemcpy(d_dnas, h_dnas, size_t(pop_size) * streamdna::GENOME_FLOATS * sizeof(float),
             cudaMemcpyHostToDevice);

  int blk = 64;
  int grd = (total + blk - 1) / blk;
  eval_bridge_kernel<<<grd, blk>>>(d_brains, d_dnas, pop_size, flags, n_worlds, base_seed,
                                   capacity, eval_mode, d_fit);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    return -1;
  }

  float *h_all = new float[total];
  cudaMemcpy(h_all, d_fit, size_t(total) * sizeof(float), cudaMemcpyDeviceToHost);
  for (int p = 0; p < pop_size; p++) {
    double s = 0.0;
    for (int w = 0; w < n_worlds; w++) s += double(h_all[p * n_worlds + w]);
    h_fit_mean[p] = static_cast<float>(s / double(n_worlds));
  }
  delete[] h_all;
  return 0;
}
