import os

import torch
from torch.utils.cpp_extension import CUDA_HOME, load

# --- Configuration ---
NUM_ROWS = 1024  # Batch Size
VOCAB_SIZE = 50000
K_VALUE = 2048
NUM_ITERATIONS = 100
NUM_WARMUPS = 10
TIMING_ATTEMPTS = 5

# --- Compilation Setup ---
if not torch.cuda.is_available() or CUDA_HOME is None:
    print("CUDA not available. Cannot run benchmarks.")
    exit()

cuda_file = "topk.cu"
if not os.path.exists(cuda_file):
    print(f"Error: {cuda_file} not found. Please ensure it is generated.")
    exit()

print(f"Compiling CUDA extension from {cuda_file}...")
try:
    topk_ext = load(
        name="topk_ext",
        sources=[cuda_file],
        extra_cuda_cflags=["-O3", f"-arch=sm_{torch.cuda.get_device_properties(0).major}0", "-std=c++17"],
        verbose=True,
    )
    print("Compilation successful.")
except Exception as e:
    print(f"Compilation failed: {e}")
    exit()


# --- Data Setup ---
def setup_data(num_rows, vocab_size, k_value):
    # Logits (Simulated output of a transformer layer)
    # Using uniform distribution to maximize histogram bin contention,
    # making the atomic adds a major bottleneck for a conservative test.
    logits = torch.randn(num_rows, vocab_size, dtype=torch.float32, device="cuda")

    # In a real scenario, rowStarts and rowEnds are used for variable-length
    # sequences. For this benchmark, we simulate full-length rows.
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    row_ends = torch.full((num_rows,), vocab_size, dtype=torch.int32, device="cuda")

    # Output buffer
    out_indices = torch.empty(num_rows, k_value, dtype=torch.int32, device="cuda")

    # Strides (standard row-major layout)
    stride0 = vocab_size
    stride1 = 1

    return logits, row_starts, row_ends, out_indices, stride0, stride1


# --- Benchmarking Function ---
def benchmark_kernel(kernel_name, logits, row_starts, row_ends, out_indices, stride0, stride1):
    # Warmup
    stream_ptr = torch.cuda.current_stream().cuda_stream
    for _ in range(NUM_WARMUPS):
        topk_ext.launch_topk_kernel(
            logits, row_starts, row_ends, out_indices, NUM_ROWS, stride0, stride1, stream_ptr, kernel_name
        )
    torch.cuda.synchronize()

    times = []

    for _ in range(TIMING_ATTEMPTS):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        stream_ptr = torch.cuda.current_stream().cuda_stream
        for _ in range(NUM_ITERATIONS):
            topk_ext.launch_topk_kernel(
                logits, row_starts, row_ends, out_indices, NUM_ROWS, stride0, stride1, stream_ptr, kernel_name
            )
        end_event.record()
        torch.cuda.synchronize()

        # event.elapsed_time() returns time in milliseconds
        elapsed_time_ms = start_event.elapsed_time(end_event) / NUM_ITERATIONS
        times.append(elapsed_time_ms)

    return min(times)


# --- PyTorch Reference Function ---
def benchmark_pytorch_ref(logits, k_value):
    # Warmup
    for _ in range(NUM_WARMUPS):
        torch.topk(logits, k_value, dim=1)
    torch.cuda.synchronize()

    times = []

    for _ in range(TIMING_ATTEMPTS):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(NUM_ITERATIONS):
            torch.topk(logits, k_value, dim=1)
        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event) / NUM_ITERATIONS
        times.append(elapsed_time_ms)

    return min(times)


# --- Main Benchmark Execution ---
def run_benchmarks():
    print("\n--- Running Top-K Benchmarks ---")
    print(f"Batch Size: {NUM_ROWS}, Vocab Size: {VOCAB_SIZE}, K: {K_VALUE}")

    logits, row_starts, row_ends, out_indices, stride0, stride1 = setup_data(NUM_ROWS, VOCAB_SIZE, K_VALUE)

    # Dictionary of kernels to test, corresponding to the string in launch_topk_kernel
    kernels_to_test = {
        "PyTorch Ref (torch.topk)": None,  # Special case for PyTorch
        "Histogram (4x Autounrolled)": "original",  # Benchmark F
        "Histogram (1x Unrolled)": "1x",  # Benchmark E
        "Histogram (8x Unrolled)": "8x",  # Benchmark G
        "Histogram (Binary Search)": "binary_search",  # Benchmark D
        "Naive Sort (Baseline)": "naive_sort",  # Benchmark A
    }

    results = {}

    for name, kernel_key in kernels_to_test.items():
        if kernel_key is None:
            # PyTorch Reference
            min_time = benchmark_pytorch_ref(logits, K_VALUE)
        else:
            # CUDA Kernels
            min_time = benchmark_kernel(kernel_key, logits, row_starts, row_ends, out_indices, stride0, stride1)

        results[name] = min_time
        print(f"{name}: {min_time:.3f} ms")

    print("\n--- Summary ---")
    best_time = min(results.values())

    for name, time_ms in results.items():
        speedup = best_time / time_ms
        if speedup == 1.0:
            print(f"[{name}] is the fastest at {time_ms:.3f} ms.")
        else:
            print(f"{name}: {time_ms:.3f} ms ({time_ms / best_time:.2f}x slower)")


if __name__ == "__main__":
    run_benchmarks()
