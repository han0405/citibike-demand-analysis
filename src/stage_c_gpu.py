"""Stage C: departures and arrivals per (station, hour-of-week) over all docked trips.

Same histogram three ways: np.add.at (unbuffered CPU scatter), np.bincount (vectorised CPU),
and a @cuda.jit grid-stride kernel with atomic adds. Results must match exactly.
Writes outputs/flow_how.npz and outputs/gpu_timing.json.
"""
import json, time
import numpy as np
from numba import cuda
from common import OUT

HOW = 168
files = sorted(OUT.glob("trips_*.npz"))
parts = [np.load(f) for f in files]
s = np.concatenate([p["s"] for p in parts]); e = np.concatenate([p["e"] for p in parts])
how = np.concatenate([p["how"] for p in parts]); end_how = np.concatenate([p["end_how"] for p in parts])
n_st = int(max(s.max(), e.max())) + 1
NB = n_st * HOW
print(f"{len(s):,} docked trips | {n_st} stations x {HOW} hours = {NB:,} bins")


def best(fn, repeat=5):
    t = []
    for _ in range(repeat):
        cuda.synchronize(); t0 = time.perf_counter(); out = fn(); cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return min(t), out


def cpu_add_at():
    dep = np.zeros(NB, np.int64); arr = np.zeros(NB, np.int64)
    np.add.at(dep, s * HOW + how, 1); np.add.at(arr, e * HOW + end_how, 1)
    return dep, arr


def cpu_bincount():
    return (np.bincount(s * HOW + how, minlength=NB), np.bincount(e * HOW + end_how, minlength=NB))


@cuda.jit
def flow_kernel(s, how, e, end_how, dep, arr):
    start = cuda.grid(1)
    stride = cuda.gridDim.x * cuda.blockDim.x
    for i in range(start, s.size, stride):              # grid-stride: any number of trips
        cuda.atomic.add(dep, s[i] * 168 + how[i], 1)       # many threads hit the same bin -> atomics
        cuda.atomic.add(arr, e[i] * 168 + end_how[i], 1)


THREADS = 256
BLOCKS = cuda.get_current_device().MULTIPROCESSOR_COUNT * 32     # enough blocks to fill every SM


def gpu_with_transfer():
    d = [cuda.to_device(x) for x in (s, how, e, end_how)]
    dep = cuda.to_device(np.zeros(NB, np.int32)); arr = cuda.to_device(np.zeros(NB, np.int32))
    flow_kernel[BLOCKS, THREADS](*d, dep, arr)
    return dep.copy_to_host(), arr.copy_to_host()


d_in = [cuda.to_device(x) for x in (s, how, e, end_how)]
d_dep = cuda.device_array(NB, np.int32); d_arr = cuda.device_array(NB, np.int32)


def gpu_kernel_only():
    d_dep[:] = 0; d_arr[:] = 0
    flow_kernel[BLOCKS, THREADS](*d_in, d_dep, d_arr)


gpu_with_transfer()                                       # JIT compile outside the timings
t_addat, (dep_a, arr_a) = best(cpu_add_at, repeat=1)      # slow: one run is enough
t_binc, (dep_b, arr_b) = best(cpu_bincount)
t_gpu_tot, (dep_g, arr_g) = best(gpu_with_transfer)
t_gpu_k, _ = best(gpu_kernel_only)
same = all(np.array_equal(x, y) for x, y in [(dep_a, dep_b), (arr_a, arr_b), (dep_b, dep_g), (arr_b, arr_g)])
assert same and dep_b.sum() == len(s) == arr_b.sum()

res = dict(n_trips=int(len(s)), n_bins=NB, threads=THREADS, blocks=BLOCKS,
           t_np_add_at=t_addat, t_np_bincount=t_binc, t_gpu_incl_transfer=t_gpu_tot, t_gpu_kernel=t_gpu_k,
           identical=bool(same), input_mb=round(sum(x.nbytes for x in (s, how, e, end_how)) / 1e6))
for k in ["t_np_add_at", "t_np_bincount", "t_gpu_incl_transfer", "t_gpu_kernel"]:
    print(f"{k:22s} {res[k]*1e3:9.1f} ms   speedup vs add.at {t_addat/res[k]:6.1f}x   vs bincount {t_binc/res[k]:5.2f}x")
print("all four histograms identical:", same, "| input copied to GPU:", res["input_mb"], "MB")
(OUT / "gpu_timing.json").write_text(json.dumps(res, indent=1))
np.savez(OUT / "flow_how.npz", dep=dep_b.reshape(n_st, HOW), arr=arr_b.reshape(n_st, HOW))
