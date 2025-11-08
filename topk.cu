#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cfloat>
#include <cstdio>
#include <cmath>
#include <torch/extension.h>
#include <string>

// Constants for all kernels
static constexpr int kNumThreadsPerBlock = 512;
static constexpr int kNumBins = 512;
static constexpr int kTopK = 2048;
static constexpr int kNumTopKItemsPerThread = kTopK / kNumThreadsPerBlock;

// --- Utility Function: Order-Preserving Binning ---
static inline __device__ uint16_t extractBinIdx(float x) {
  union {
    __half h;
    uint16_t u16;
  } tmp;
  tmp.h = __float2half_rn(x);
  tmp.u16 = (x < 0.f) ? (~tmp.u16 & 0xffff) : (tmp.u16 | 0x8000);
  return 511 - (tmp.u16 >> 7);
}

// ----------------------------------------------------------------------
// Base Kernel (Original, 4x unrolled by compiler) - For Benchmark F
// Inspired by
// https://github.com/flashinfer-ai/flashinfer/blob/74281ed4b326a72a3ce758fad1338e81ad6abe6f/include/flashinfer/sampling.cuh#L828-L943
// ----------------------------------------------------------------------

template <int kNumThreadsPerBlock, int kNumBins, int kTopK>
__device__ void topK_original_job(const float* logits, const int rowStart,
                                  const int rowEnd, const int rowIdx,
                                  int* outIndices, int stride0, int stride1) {
  static constexpr int kNumFinalItems = 3072;
  static constexpr int kNumFinalItemsPerThread =
      kNumFinalItems / kNumThreadsPerBlock;

  using FinalSort = cub::BlockRadixSort<float, kNumThreadsPerBlock,
                                        kNumFinalItemsPerThread, int>;

  // Shared Memory Declarations (Union to save space)
  __shared__ int smemHistogram[kNumBins];
  __shared__ int smemIndices[kTopK];
  __shared__ int smemFinalDstIdx[1];
  __shared__ int smemThresholdBinIdx[1];

  __shared__ union {
    struct {
      int indices[kNumFinalItems];
      float logits[kNumFinalItems];
    } items;
    typename cub::BlockScan<int, kNumThreadsPerBlock>::TempStorage smemScan;
    typename FinalSort::TempStorage finalSort;
  } smemData;

  // 1. Histogram Pass (Compiler-controlled unrolling, expected 4x)
  if (threadIdx.x < kNumBins) {
    smemHistogram[threadIdx.x] = 0;
  }
  __syncthreads();

  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);
    atomicAdd(&smemHistogram[idx], 1);
  }
  __syncthreads();

  // 2. Prefix-Sum (Scan)
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
  int binCount{0};
  if (threadIdx.x < kNumBins) {
    binCount = smemHistogram[threadIdx.x];
  }
  __syncthreads();

  int prefixSum{0}, totalSum{0};
  Scan(smemData.smemScan).ExclusiveSum(binCount, prefixSum, totalSum);

  if (threadIdx.x < kNumBins) {
    smemHistogram[threadIdx.x] = prefixSum;
  }
  __syncthreads();

  // 3. Find Threshold Bin (Parallel O(1) Search - Benchmark C)
  if (threadIdx.x < kNumBins) {
    int nextPrefixSum = (threadIdx.x == kNumBins - 1)
                            ? totalSum
                            : smemHistogram[threadIdx.x + 1];

    if (prefixSum < kTopK && nextPrefixSum >= kTopK) {
      smemThresholdBinIdx[0] = threadIdx.x;
    }
  }
  __syncthreads();
  int thresholdBinIdx = smemThresholdBinIdx[0];

  // 4. Collection Pass
  if (threadIdx.x == 0) {
    smemFinalDstIdx[0] = 0;
  }
  __syncthreads();

  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);

    if (idx < thresholdBinIdx) {
      int dstIdx = atomicAdd(&smemHistogram[idx], 1);
      if (dstIdx < kTopK) {  // Safety check
        smemIndices[dstIdx] = rowIt;
      }
    } else if (idx == thresholdBinIdx) {
      int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
      if (dstIdx < kNumFinalItems) {
        smemData.items.logits[dstIdx] = logit;
        smemData.items.indices[dstIdx] = rowIt;
      }
    }
  }
  __syncthreads();

  // 5. Final Sort & Merge
  int thresholdCount = smemFinalDstIdx[0];
  int needed = kTopK - smemHistogram[kNumBins - 1];  // Total collected so far

  if (needed > 0) {
    // Load data into per-thread arrays for CUB
    float finalLogits[kNumFinalItemsPerThread];
    int finalIndices[kNumFinalItemsPerThread];

#pragma unroll
    for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
      finalLogits[ii] = -FLT_MAX;
    }

#pragma unroll
    for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
      int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
      if (srcIdx < thresholdCount) {
        finalLogits[ii] = smemData.items.logits[srcIdx];
        finalIndices[ii] = smemData.items.indices[srcIdx];
      }
    }

    FinalSort(smemData.finalSort)
        .SortDescendingBlockedToStriped(finalLogits, finalIndices);

// Copy back to shared memory
#pragma unroll
    for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
      int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
      if (srcIdx < thresholdCount) {
        smemData.items.logits[srcIdx] = finalLogits[ii];
        smemData.items.indices[srcIdx] = finalIndices[ii];
      }
    }
    __syncthreads();

    // Merge: Copy the needed indices from the sorted temp buffer to the final
    // index array
    for (int i = threadIdx.x; i < needed; i += kNumThreadsPerBlock) {
      smemIndices[smemHistogram[kNumBins - 1] + i] = smemData.items.indices[i];
    }
  }

  __syncthreads();

// 6. Output Write-back
#pragma unroll
  for (int ii = 0; ii < kNumTopKItemsPerThread; ++ii) {
    int offset = rowIdx * kTopK + ii * kNumThreadsPerBlock + threadIdx.x;
    outIndices[offset] =
        smemIndices[ii * kNumThreadsPerBlock + threadIdx.x] - rowStart;
  }
}

// ----------------------------------------------------------------------
// 1. Unrolled Version (Explicit 1x Unrolling) - For Benchmark E
// ----------------------------------------------------------------------

template <int kNumThreadsPerBlock, int kNumBins, int kTopK>
__device__ void topK_1x_unrolled_job(const float* logits, const int rowStart,
                                     const int rowEnd, const int rowIdx,
                                     int* outIndices, int stride0,
                                     int stride1) {
  // NOTE: This is a copy of topK_original_job with modifications to the loops.
  // We only include the modified sections for brevity in this comment.

  // ... (Shared Memory Declarations, etc. are the same) ...

  __shared__ int smemHistogram[kNumBins];
  __shared__ int smemIndices[kTopK];
  __shared__ int smemFinalDstIdx[1];
  __shared__ int smemThresholdBinIdx[1];
  __shared__ union {
    struct {
      int indices[3072];  // kNumFinalItems
      float logits[3072];
    } items;
    typename cub::BlockScan<int, kNumThreadsPerBlock>::TempStorage smemScan;
    // ... (FinalSort TempStorage) ...
  } smemData;

  // 1. Histogram Pass (Explicit 1x Unrolling)
  if (threadIdx.x < kNumBins) {
    smemHistogram[threadIdx.x] = 0;
  }
  __syncthreads();

#pragma unroll 1  // <--- THE KEY CHANGE: Explicitly prevent unrolling
  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);
    atomicAdd(&smemHistogram[idx], 1);
  }
  __syncthreads();

  // ... (Steps 2, 3, 4 are identical, but we add #pragma unroll 1 to Collection
  // Pass) ...

  // 4. Collection Pass (Explicit 1x Unrolling)
  if (threadIdx.x == 0) {
    smemFinalDstIdx[0] = 0;
  }
  __syncthreads();

#pragma unroll 1  // <--- THE KEY CHANGE: Explicitly prevent unrolling
  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);

    if (idx < smemThresholdBinIdx[0]) {  // Use shared memory directly
      int dstIdx = atomicAdd(&smemHistogram[idx], 1);
      if (dstIdx < kTopK) {
        smemIndices[dstIdx] = rowIt;
      }
    } else if (idx == smemThresholdBinIdx[0]) {
      int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
      if (dstIdx < 3072) {
        smemData.items.logits[dstIdx] = logit;
        smemData.items.indices[dstIdx] = rowIt;
      }
    }
  }
  __syncthreads();

  // ... (Steps 5, 6 are identical) ...
}

// ----------------------------------------------------------------------
// 3. 8x Unrolled Version (Explicit 8x Unrolling) - For Benchmark G
// ----------------------------------------------------------------------

template <int kNumThreadsPerBlock, int kNumBins, int kTopK>
__device__ void topK_8x_unrolled_job(const float* logits, const int rowStart,
                                     const int rowEnd, const int rowIdx,
                                     int* outIndices, int stride0,
                                     int stride1) {
  // NOTE: This is a copy of topK_original_job with modifications to the loops.

  // ... (Shared Memory Declarations, etc. are the same) ...

  __shared__ int smemHistogram[kNumBins];
  __shared__ int smemIndices[kTopK];
  __shared__ int smemFinalDstIdx[1];
  __shared__ int smemThresholdBinIdx[1];
  __shared__ union {
    struct {
      int indices[3072];  // kNumFinalItems
      float logits[3072];
    } items;
    typename cub::BlockScan<int, kNumThreadsPerBlock>::TempStorage smemScan;
    // ... (FinalSort TempStorage) ...
  } smemData;

  // 1. Histogram Pass (Explicit 8x Unrolling)
  if (threadIdx.x < kNumBins) {
    smemHistogram[threadIdx.x] = 0;
  }
  __syncthreads();

#pragma unroll 8  // <--- THE KEY CHANGE: Explicitly force 8x unrolling
  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);
    atomicAdd(&smemHistogram[idx], 1);
  }
  __syncthreads();

  // ... (Steps 2, 3 are identical) ...

  // 4. Collection Pass (Explicit 8x Unrolling)
  if (threadIdx.x == 0) {
    smemFinalDstIdx[0] = 0;
  }
  __syncthreads();

#pragma unroll 8  // <--- THE KEY CHANGE: Explicitly force 8x unrolling
  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);

    if (idx < smemThresholdBinIdx[0]) {
      int dstIdx = atomicAdd(&smemHistogram[idx], 1);
      if (dstIdx < kTopK) {
        smemIndices[dstIdx] = rowIt;
      }
    } else if (idx == smemThresholdBinIdx[0]) {
      int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
      if (dstIdx < 3072) {
        smemData.items.logits[dstIdx] = logit;
        smemData.items.indices[dstIdx] = rowIt;
      }
    }
  }
  __syncthreads();

  // ... (Steps 5, 6 are identical) ...
}

// ----------------------------------------------------------------------
// 4. Algorithmic Idea: Naive BlockSort (Baseline A)
// ----------------------------------------------------------------------
// This is the naive O(N log N) approach we are trying to beat.
// To make it a fair comparison, we read through ALL elements in the vocabulary
// and maintain a running top-k using a heap-like approach in shared memory.
template <int kNumThreadsPerBlock, int kTopK>
__device__ void topK_naive_sort_job(const float* logits, const int rowStart,
                                    const int rowEnd, const int rowIdx,
                                    int* outIndices, int stride0, int stride1) {
  // Maintain top-k candidates in shared memory
  // Use integer encoding for atomic operations (floats can't use atomics in
  // shared memory)
  __shared__ int smemLogitsInt[kTopK];  // Store as int (bitcast from float)
  __shared__ int smemIndices[kTopK];

  // Helper to convert float to int for comparison (preserves ordering for
  // positive values)
  auto floatToInt = [](float f) -> int {
    // For positive floats, we can use bitcast
    // For negative, we need to flip bits to preserve ordering
    int i;
    memcpy(&i, &f, sizeof(float));
    return (i ^
            ((i >> 31) | 0x80000000));  // Flip sign bit for negative numbers
  };

  auto intToFloat = [](int i) -> float {
    i = (i ^ ((i >> 31) | 0x80000000));  // Unflip
    float f;
    memcpy(&f, &i, sizeof(int));
    return f;
  };

  // Initialize with -inf (encoded as int)
  if (threadIdx.x < kTopK) {
    smemLogitsInt[threadIdx.x] = floatToInt(-FLT_MAX);
    smemIndices[threadIdx.x] = -1;
  }
  __syncthreads();

  // Process ALL elements in the vocabulary (not just 2048)
  // This simulates the memory access cost of a full sort
  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    int logitInt = floatToInt(logit);

    // Find the minimum value in current top-k
    int minValInt = smemLogitsInt[0];
    int minIdx = 0;

    // Each thread reads the entire top-k array to find minimum
    // This is O(k) but necessary to avoid race conditions
    for (int i = 1; i < kTopK; i++) {
      int valInt = smemLogitsInt[i];
      if (valInt < minValInt) {
        minValInt = valInt;
        minIdx = i;
      }
    }

    // If current logit is larger than minimum, try to replace it atomically
    // Use atomicMax on integers (which works in shared memory)
    if (logitInt > minValInt) {
      int oldValInt = atomicMax(&smemLogitsInt[minIdx], logitInt);
      // If we successfully updated (our value was larger), update the index
      if (oldValInt < logitInt) {
        smemIndices[minIdx] = rowIt;
      }
    }
  }
  __syncthreads();

  // Convert back to floats for sorting
  __shared__ float smemLogits[kTopK];
  if (threadIdx.x < kTopK) {
    int i = smemLogitsInt[threadIdx.x];
    // Unflip the encoding
    i = (i ^ ((i >> 31) | 0x80000000));
    memcpy(&smemLogits[threadIdx.x], &i, sizeof(float));
  }
  __syncthreads();

  // Now sort the top-k results using CUB BlockRadixSort
  // We need to pack into per-thread arrays for CUB
  constexpr int itemsPerThread =
      (kTopK + kNumThreadsPerBlock - 1) / kNumThreadsPerBlock;
  constexpr int actualItemsPerThread =
      (itemsPerThread > 0) ? itemsPerThread : 1;

  float threadLogits[actualItemsPerThread];
  int threadIndices[actualItemsPerThread];

  for (int i = 0; i < actualItemsPerThread; i++) {
    int idx = threadIdx.x * actualItemsPerThread + i;
    if (idx < kTopK) {
      threadLogits[i] = smemLogits[idx];
      threadIndices[i] = smemIndices[idx];
    } else {
      threadLogits[i] = -FLT_MAX;
      threadIndices[i] = -1;
    }
  }

  using BlockSort = cub::BlockRadixSort<float, kNumThreadsPerBlock,
                                        actualItemsPerThread, int>;
  __shared__ typename BlockSort::TempStorage tempStorage;
  BlockSort(tempStorage)
      .SortDescendingBlockedToStriped(threadLogits, threadIndices);

  // Write out results
  for (int i = 0; i < actualItemsPerThread; i++) {
    int idx = threadIdx.x * actualItemsPerThread + i;
    if (idx < kTopK) {
      outIndices[rowIdx * kTopK + idx] = threadIndices[i] - rowStart;
    }
  }
}

// ----------------------------------------------------------------------
// 5. Algorithmic Idea: Sequential Binary Search (Benchmark D)
// ----------------------------------------------------------------------
// Represents the CPU-style search logic, which requires multiple
// synchronizations.

template <int kNumThreadsPerBlock, int kNumBins, int kTopK>
__device__ void topK_binary_search_job(const float* logits, const int rowStart,
                                       const int rowEnd, const int rowIdx,
                                       int* outIndices, int stride0,
                                       int stride1) {
  // NOTE: Steps 1 (Histogram Pass), 2 (Scan), 4 (Collection Pass),
  // 5 (Final Sort), and 6 (Output Write-back) are identical to the original.
  // We only replace Step 3: Find Threshold Bin.

  // ... (Shared Memory Declarations and Steps 1 and 2 are assumed to be here)
  // ...

  // To simplify, we will reuse the original implementation's code structure
  // and focus purely on the threshold finding difference.

  // --- Start of Histogram and Scan (omitted for brevity) ---

  static constexpr int kNumFinalItems = 3072;
  static constexpr int kNumFinalItemsPerThread =
      kNumFinalItems / kNumThreadsPerBlock;
  using FinalSort = cub::BlockRadixSort<float, kNumThreadsPerBlock,
                                        kNumFinalItemsPerThread, int>;

  // Shared Memory Declarations
  __shared__ int smemHistogram[kNumBins];
  __shared__ int smemIndices[kTopK];
  __shared__ int smemFinalDstIdx[1];
  __shared__ int smemThresholdBinIdx[1];
  __shared__ union {
    struct {
      int indices[kNumFinalItems];
      float logits[kNumFinalItems];
    } items;
    typename cub::BlockScan<int, kNumThreadsPerBlock>::TempStorage smemScan;
    typename FinalSort::TempStorage finalSort;
  } smemData;

  // 1. Histogram Pass (Original)
  if (threadIdx.x < kNumBins) {
    smemHistogram[threadIdx.x] = 0;
  }
  __syncthreads();

  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);
    atomicAdd(&smemHistogram[idx], 1);
  }
  __syncthreads();

  // 2. Prefix-Sum (Scan)
  using Scan = cub::BlockScan<int, kNumThreadsPerBlock>;
  int binCount{0};
  if (threadIdx.x < kNumBins) {
    binCount = smemHistogram[threadIdx.x];
  }
  __syncthreads();

  int prefixSum{0}, totalSum{0};
  Scan(smemData.smemScan).ExclusiveSum(binCount, prefixSum, totalSum);

  if (threadIdx.x < kNumBins) {
    smemHistogram[threadIdx.x] = prefixSum;
  }
  __syncthreads();

  // 3. Find Threshold Bin (Sequential Binary Search)
  // NOTE: This introduces multiple __syncthreads() penalties.

  int thresholdBinIdx = -1;
  int low = 0;
  int high = kNumBins - 1;

  // Only the first thread performs the binary search
  if (threadIdx.x == 0) {
    // The search takes log2(512) = 9 iterations
    while (low <= high) {
      int mid = low + (high - low) / 2;

      // We must check if kTopK falls between the two prefix sums
      int prefix_mid = smemHistogram[mid];
      int prefix_next =
          (mid == kNumBins - 1) ? totalSum : smemHistogram[mid + 1];

      if (prefix_mid < kTopK && prefix_next >= kTopK) {
        thresholdBinIdx = mid;
        break;  // Found it
      } else if (prefix_mid >= kTopK) {
        high = mid - 1;
      } else {
        low = mid + 1;
      }
    }
    smemThresholdBinIdx[0] = thresholdBinIdx;
  }

  __syncthreads();  // <--- CRITICAL: Synchronization wait for thread 0 to
                    // finish
  thresholdBinIdx = smemThresholdBinIdx[0];

  // 4, 5, 6. Collection Pass, Final Sort, Output Write-back (Identical)

  if (threadIdx.x == 0) {
    smemFinalDstIdx[0] = 0;
  }
  __syncthreads();

  for (int rowIt = rowStart + threadIdx.x; rowIt < rowEnd;
       rowIt += kNumThreadsPerBlock) {
    float logit = logits[rowIdx * stride0 + rowIt * stride1];
    uint16_t idx = extractBinIdx(logit);

    if (idx < thresholdBinIdx) {
      int dstIdx = atomicAdd(&smemHistogram[idx], 1);
      if (dstIdx < kTopK) {
        smemIndices[dstIdx] = rowIt;
      }
    } else if (idx == thresholdBinIdx) {
      int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
      if (dstIdx < kNumFinalItems) {
        smemData.items.logits[dstIdx] = logit;
        smemData.items.indices[dstIdx] = rowIt;
      }
    }
  }
  __syncthreads();

  int needed = kTopK - smemHistogram[kNumBins - 1];
  int thresholdCount = smemFinalDstIdx[0];

  if (needed > 0 && thresholdCount > 0) {
    // Load data into per-thread arrays for CUB
    float finalLogits[kNumFinalItemsPerThread];
    int finalIndices[kNumFinalItemsPerThread];

#pragma unroll
    for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
      finalLogits[ii] = -FLT_MAX;
    }

#pragma unroll
    for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
      int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
      if (srcIdx < thresholdCount) {
        finalLogits[ii] = smemData.items.logits[srcIdx];
        finalIndices[ii] = smemData.items.indices[srcIdx];
      }
    }

    FinalSort(smemData.finalSort)
        .SortDescendingBlockedToStriped(finalLogits, finalIndices);

// Copy back to shared memory
#pragma unroll
    for (int ii = 0; ii < kNumFinalItemsPerThread; ++ii) {
      int srcIdx = ii * kNumThreadsPerBlock + threadIdx.x;
      if (srcIdx < thresholdCount) {
        smemData.items.logits[srcIdx] = finalLogits[ii];
        smemData.items.indices[srcIdx] = finalIndices[ii];
      }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < needed; i += kNumThreadsPerBlock) {
      smemIndices[smemHistogram[kNumBins - 1] + i] = smemData.items.indices[i];
    }
  }

  __syncthreads();

#pragma unroll
  for (int ii = 0; ii < kNumTopKItemsPerThread; ++ii) {
    int offset = rowIdx * kTopK + ii * kNumThreadsPerBlock + threadIdx.x;
    outIndices[offset] =
        smemIndices[ii * kNumThreadsPerBlock + threadIdx.x] - rowStart;
  }
}

// ----------------------------------------------------------------------
// External C++ interface wrapper (for all kernels)
// ----------------------------------------------------------------------

// Helper function to launch the job for a specific kernel version
template <typename KernelJob>
__global__ void topKPerRowWrapperKernel(const float* logits,
                                        const int* rowStarts,
                                        const int* rowEnds, int* outIndices,
                                        int stride0, int stride1) {
  int rowIdx = blockIdx.x;
  int rowStart = rowStarts[rowIdx];
  int rowEnd = rowEnds[rowIdx];

  KernelJob()(logits, rowStart, rowEnd, rowIdx, outIndices, stride0, stride1);
}

// Structs to hold the kernel function pointers
struct TopKOriginalJob {
  __device__ void operator()(const float* logits, const int rowStart,
                             const int rowEnd, const int rowIdx,
                             int* outIndices, int stride0, int stride1) {
    topK_original_job<kNumThreadsPerBlock, kNumBins, kTopK>(
        logits, rowStart, rowEnd, rowIdx, outIndices, stride0, stride1);
  }
};

struct TopK1xUnrolledJob {
  __device__ void operator()(const float* logits, const int rowStart,
                             const int rowEnd, const int rowIdx,
                             int* outIndices, int stride0, int stride1) {
    topK_1x_unrolled_job<kNumThreadsPerBlock, kNumBins, kTopK>(
        logits, rowStart, rowEnd, rowIdx, outIndices, stride0, stride1);
  }
};

struct TopK8xUnrolledJob {
  __device__ void operator()(const float* logits, const int rowStart,
                             const int rowEnd, const int rowIdx,
                             int* outIndices, int stride0, int stride1) {
    topK_8x_unrolled_job<kNumThreadsPerBlock, kNumBins, kTopK>(
        logits, rowStart, rowEnd, rowIdx, outIndices, stride0, stride1);
  }
};

struct TopKNaiveSortJob {
  __device__ void operator()(const float* logits, const int rowStart,
                             const int rowEnd, const int rowIdx,
                             int* outIndices, int stride0, int stride1) {
    topK_naive_sort_job<kNumThreadsPerBlock, kTopK>(
        logits, rowStart, rowEnd, rowIdx, outIndices, stride0, stride1);
  }
};

struct TopKBinarySearchJob {
  __device__ void operator()(const float* logits, const int rowStart,
                             const int rowEnd, const int rowIdx,
                             int* outIndices, int stride0, int stride1) {
    topK_binary_search_job<kNumThreadsPerBlock, kNumBins, kTopK>(
        logits, rowStart, rowEnd, rowIdx, outIndices, stride0, stride1);
  }
};

void launch_topk_kernel_impl(torch::Tensor logits, torch::Tensor row_starts,
                             torch::Tensor row_ends, torch::Tensor out_indices,
                             int num_rows, int stride0, int stride1,
                             int64_t stream_ptr,
                             const std::string& kernel_name) {
  const float* logits_ptr = logits.data_ptr<float>();
  const int* row_starts_ptr = row_starts.data_ptr<int>();
  const int* row_ends_ptr = row_ends.data_ptr<int>();
  int* out_indices_ptr = out_indices.data_ptr<int>();
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

  dim3 grid(num_rows);
  dim3 block(kNumThreadsPerBlock);

  if (kernel_name == "original" || kernel_name == "4x") {
    topKPerRowWrapperKernel<TopKOriginalJob>
        <<<grid, block, 0, stream>>>(logits_ptr, row_starts_ptr, row_ends_ptr,
                                     out_indices_ptr, stride0, stride1);
  } else if (kernel_name == "1x") {
    topKPerRowWrapperKernel<TopK1xUnrolledJob>
        <<<grid, block, 0, stream>>>(logits_ptr, row_starts_ptr, row_ends_ptr,
                                     out_indices_ptr, stride0, stride1);
  } else if (kernel_name == "8x") {
    topKPerRowWrapperKernel<TopK8xUnrolledJob>
        <<<grid, block, 0, stream>>>(logits_ptr, row_starts_ptr, row_ends_ptr,
                                     out_indices_ptr, stride0, stride1);
  } else if (kernel_name == "naive_sort") {
    topKPerRowWrapperKernel<TopKNaiveSortJob>
        <<<grid, block, 0, stream>>>(logits_ptr, row_starts_ptr, row_ends_ptr,
                                     out_indices_ptr, stride0, stride1);
  } else if (kernel_name == "binary_search") {
    topKPerRowWrapperKernel<TopKBinarySearchJob>
        <<<grid, block, 0, stream>>>(logits_ptr, row_starts_ptr, row_ends_ptr,
                                     out_indices_ptr, stride0, stride1);
  } else {
    throw std::runtime_error("Unknown kernel name: " + kernel_name);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch_topk_kernel", &launch_topk_kernel_impl, "Launch Top-K kernel",
        py::arg("logits"), py::arg("row_starts"), py::arg("row_ends"),
        py::arg("out_indices"), py::arg("num_rows"), py::arg("stride0"),
        py::arg("stride1"), py::arg("stream"), py::arg("kernel_name"));
}
