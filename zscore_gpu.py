# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numba-cuda[cu12]", "numpy<2.4", "nibabel", "matplotlib", "pandas"]
# ///
"""Global z-score normalization of MRI volumes: NumPy vs Numba CUDA.

Three versions, all computing z = (x - mean) / std over every training voxel:
  numpy        sequential reference on the CPU
  gpu_chunked  Optimization A: GPU, each thread owns one block of neighboring voxels,
               so threads running together read addresses that are far apart
  gpu_coalesced  Optimization B: same kernels, same thread count, same reduction, but
               adjacent threads read adjacent voxels (coalesced access)

numpy vs gpu_chunked isolates A.  gpu_chunked vs gpu_coalesced isolates B.

Usage:
  uv run zscore_gpu.py                                   (generated data)
  uv run zscore_gpu.py --images "C:/path/to/images"      (your scans)
  add --people train_people.txt to use only the training people (one ID per line)
"""
import argparse
import math
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import pandas as pd
from numba import cuda

BLOCK = 256            # threads per block (a power of two, needed by the tree reduction)
NUM_BLOCKS = 256       # blocks per launch, so 65,536 threads in total


# ---------------------------------------------------------------- 1. sequential baseline
def normalize_numpy(x):
    mean = x.mean(dtype=np.float64)
    std = x.std(dtype=np.float64)                    # population std (ddof=0)
    if std == 0.0:                                   # constant input: avoid dividing by 0
        return np.zeros_like(x), float(mean), 0.0
    return ((x - mean) / std).astype(np.float32), float(mean), float(std)


# ---------------------------------------------------------------- 2. GPU kernels
# Thread t of T handles either
#   chunked:    voxels t*c, t*c+1, ..., (t+1)*c-1     where c = ceil(n / T)
#   coalesced:  voxels t, t+T, t+2T, ...
# Only (start, stop, step) differs, so the two versions do the same arithmetic.
@cuda.jit(device=True)
def voxel_range(t, total, n, coalesced):
    if coalesced:
        return t, n, total
    chunk = (n + total - 1) // total
    return t * chunk, min((t + 1) * chunk, n), 1


@cuda.jit
def partial_sums(x, partial, coalesced):
    t = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    start, stop, step = voxel_range(t, partial.shape[0], x.shape[0], coalesced)
    total = 0.0                                      # float64: float32 would lose accuracy
    i = start
    while i < stop:
        total += x[i]
        i += step
    partial[t] = total


@cuda.jit
def partial_squared_differences(x, mean, partial, coalesced):
    t = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    start, stop, step = voxel_range(t, partial.shape[0], x.shape[0], coalesced)
    total = 0.0
    i = start
    while i < stop:
        d = x[i] - mean
        total += d * d
        i += step
    partial[t] = total


@cuda.jit
def combine(src, count, dst):
    """Each block adds up to BLOCK values with a tree reduction in shared memory."""
    tid = cuda.threadIdx.x
    buf = cuda.shared.array(BLOCK, np.float64)
    i = cuda.blockIdx.x * BLOCK + tid
    buf[tid] = src[i] if i < count else 0.0
    cuda.syncthreads()
    half = BLOCK // 2
    while half > 0:
        if tid < half:
            buf[tid] += buf[tid + half]
        cuda.syncthreads()                           # finish this level before the next
        half //= 2
    if tid == 0:
        dst[cuda.blockIdx.x] = buf[0]


@cuda.jit
def normalize_voxels(x, z, mean, std, total_threads, coalesced):
    t = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    start, stop, step = voxel_range(t, total_threads, x.shape[0], coalesced)
    i = start
    while i < stop:
        z[i] = (x[i] - mean) / std                   # each voxel is written by one thread
        i += step


# ---------------------------------------------------------------- 3. GPU driver
class GpuNormalizer:
    def __init__(self, coalesced, num_blocks=NUM_BLOCKS):
        self.coalesced = coalesced
        self.grid = (num_blocks, BLOCK)
        self.threads = num_blocks * BLOCK
        self.partial = cuda.device_array(self.threads, np.float64)
        self.levels = []                             # buffers: 65,536 -> 256 -> 1
        count = self.threads
        while count > 1:
            count = (count + BLOCK - 1) // BLOCK
            self.levels.append(cuda.device_array(count, np.float64))

    def reduce(self):
        src, count = self.partial, self.threads
        for dst in self.levels:
            combine[dst.shape[0], BLOCK](src, count, dst)
            src, count = dst, dst.shape[0]
        return float(src.copy_to_host()[0])          # waits for the kernels to finish

    def compute(self, x, z):
        """x and z are already on the GPU. Returns mean, std."""
        n = x.shape[0]
        partial_sums[self.grid](x, self.partial, self.coalesced)
        mean = self.reduce() / n
        partial_squared_differences[self.grid](x, mean, self.partial, self.coalesced)
        std = math.sqrt(self.reduce() / n)
        if std == 0.0:
            z[:] = np.float32(0.0)
        else:
            normalize_voxels[self.grid](x, z, mean, std, self.threads, self.coalesced)
        cuda.synchronize()                           # so the timer includes all GPU work
        return mean, std


# ---------------------------------------------------------------- 4. correctness checks
def check(z, reference, tolerance):
    same_shape = z.shape == reference.shape
    diff = z.astype(np.float64) - reference
    out = {"max_abs_error": float(np.abs(diff).max()),
           "rmse": float(np.sqrt(np.mean(diff ** 2))),
           "z_mean": float(z.mean(dtype=np.float64)),
           "z_std": float(z.std(dtype=np.float64))}
    target_std = 1.0 if reference.any() else 0.0     # constant input gives all zeros
    out["passed"] = bool(same_shape and np.isfinite(z).all()
                         and out["max_abs_error"] <= tolerance
                         and abs(out["z_mean"]) <= 1e-4
                         and abs(out["z_std"] - target_std) <= 1e-4)
    return out


def check_edge_cases(gpus, tolerance):
    rng = np.random.default_rng(0)
    cases = {"constant (std = 0)": np.full(5000, 7.0, np.float32),
             "all zeros": np.zeros(5000, np.float32),
             "one voxel": np.array([3.0], np.float32),
             "fewer voxels than threads": rng.normal(500, 200, 777).astype(np.float32),
             "uneven split": rng.normal(500, 200, 100_003).astype(np.float32)}
    everything_ok = True
    for label, x in cases.items():
        reference, _, _ = normalize_numpy(x)
        for name, gpu in gpus.items():
            dx, dz = cuda.to_device(x), cuda.device_array(x.shape[0], np.float32)
            gpu.compute(dx, dz)
            ok = check(dz.copy_to_host(), reference, tolerance)["passed"]
            everything_ok &= ok
            print(f"  {'PASS' if ok else 'FAIL'}  {name:14s} {label}")
    return everything_ok


# ---------------------------------------------------------------- 5. data
def load_voxels(folder, people_file, max_voxels):
    import nibabel as nib
    files = sorted(f for f in Path(folder).iterdir() if f.name.endswith((".img", ".nii.gz")))
    if people_file:
        people = {p.strip().lower() for p in Path(people_file).read_text().split()}
        files = [f for f in files if f.name.rsplit("_", 1)[0].lower() in people]
    if not files:
        sys.exit(f"No matching .img or .nii.gz files found in {folder}")
    parts, count = [], 0
    for f in files:
        volume = nib.load(f).get_fdata(dtype=np.float32, caching="unchanged")
        data = volume.ravel()
        if not parts:                                # start at the center of the head, so
            center = tuple(s // 2 for s in volume.shape)     # small tests aren't background
            data = data[np.ravel_multi_index(center, volume.shape):]
        parts.append(data)
        count += data.size
        if count >= max_voxels:
            break
    print(f"Loaded {len(parts)} of {len(files)} scans")
    return np.ascontiguousarray(np.concatenate(parts)[:max_voxels])


# ---------------------------------------------------------------- 6. benchmark
def timed(function, trials):
    times = []
    for _ in range(trials):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return np.array(times)


def summarize(version, n, compute, total, base_compute, quality):
    med = np.median(compute)
    return {"version": version, "voxels": n,
            "compute_ms": med * 1e3,
            "compute_iqr_ms": (np.percentile(compute, 75) - np.percentile(compute, 25)) * 1e3,
            "with_transfer_ms": np.median(total) * 1e3,
            "speedup": base_compute / med,
            "speedup_with_transfer": base_compute / np.median(total),
            "million_voxels_per_s": n / med / 1e6, **quality}


def benchmark(data, sizes, gpus, trials, tolerance):
    rows = []
    for n in sizes:
        x = data[:n]
        print(f"\n{n:,} voxels")
        reference, _, _ = normalize_numpy(x)
        cpu = timed(lambda: normalize_numpy(x), trials)
        base = np.median(cpu)
        rows.append(summarize("numpy", n, cpu, cpu, base, check(reference, reference, tolerance)))
        for name, gpu in gpus.items():
            dx, dz = cuda.to_device(x), cuda.device_array(n, np.float32)
            gpu.compute(dx, dz)                      # warm-up, not timed
            compute = timed(lambda: gpu.compute(dx, dz), trials)
            z = np.empty(n, np.float32)

            def round_trip():
                dx.copy_to_device(x)
                gpu.compute(dx, dz)
                dz.copy_to_host(z)
            total = timed(round_trip, trials)
            rows.append(summarize(name, n, compute, total, base, check(z, reference, tolerance)))
            del dx, dz
        for r in rows[-1 - len(gpus):]:
            print(f"  {r['version']:14s} {r['compute_ms']:10.3f} ms   speedup {r['speedup']:7.2f}x"
                  f"   with transfer {r['speedup_with_transfer']:7.2f}x"
                  f"   {'PASS' if r['passed'] else 'FAIL'}")
    return pd.DataFrame(rows)


def plot(table, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {"numpy": ("#555555", "o"), "gpu_chunked": ("#d95f02", "s"),
              "gpu_coalesced": ("#1b6ca8", "^")}
    for version, g in table.groupby("version", sort=False):
        color, marker = styles[version]
        ax.plot(g["voxels"], g["compute_ms"], color=color, marker=marker, label=version)
        if version != "numpy":
            ax.plot(g["voxels"], g["with_transfer_ms"], color=color, marker=marker,
                    linestyle="--", alpha=0.6, label=f"{version} + transfer")
    ax.set(xscale="log", yscale="log", xlabel="Voxels", ylabel="Median runtime (ms)",
           title="Z-score normalization runtime")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", help="folder of .img or .nii.gz scans (default: generated data)")
    p.add_argument("--people", help="text file listing the training people, e.g. C001")
    p.add_argument("--sizes", type=float, nargs="+",
                   default=[1e4, 1e5, 1e6, 1e7, 5e7, 1e8], help="voxel counts to test")
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--tolerance", type=float, default=1e-5)
    p.add_argument("--blocks", type=int, default=NUM_BLOCKS)
    p.add_argument("--out", default="results")
    a = p.parse_args()

    if not cuda.is_available():
        sys.exit("No usable NVIDIA GPU found. Run nvidia-smi to check the GPU and driver.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    largest = int(max(a.sizes))
    if a.images:
        data = load_voxels(a.images, a.people, largest)
    else:
        print("Using generated data (add --images to use your scans)")
        data = np.random.default_rng(42).gamma(2.0, 250.0, largest).astype(np.float32)
    sizes = sorted({min(int(s), data.size) for s in a.sizes})

    name = getattr(cuda.get_current_device(), "name", "simulator")
    gpu_name = name.decode() if isinstance(name, bytes) else str(name)
    info = [f"GPU: {gpu_name}", f"CPU: {platform.processor() or platform.machine()}",
            f"OS: {platform.platform()}", f"Python: {platform.python_version()}",
            f"NumPy: {np.__version__}", f"Numba: {numba.__version__}",
            f"Data: {a.images or 'generated, seed 42'}", f"Trials: {a.trials}",
            f"GPU threads: {a.blocks * BLOCK}", f"Tolerance: {a.tolerance}"]
    print("\n".join(info))
    (out / "environment.txt").write_text("\n".join(info))

    gpus = {"gpu_chunked": GpuNormalizer(False, a.blocks),
            "gpu_coalesced": GpuNormalizer(True, a.blocks)}
    print("\nEdge cases")
    ok = check_edge_cases(gpus, a.tolerance)         # also compiles the kernels
    table = benchmark(data, sizes, gpus, a.trials, a.tolerance)
    table.to_csv(out / "results.csv", index=False)
    plot(table, out / "runtime.png")
    ok = ok and bool(table["passed"].all())
    print(f"\n{'All correctness checks passed.' if ok else 'SOME CHECKS FAILED.'} "
          f"Saved results.csv, runtime.png and environment.txt in {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
