"""Early reservation of GPU memory for a job on a shared machine (development log 8.37).

A queued job is handed a GPU when its free memory crosses a threshold, but the job reads its weights from the network
disk for several minutes before it allocates them, and in that window the GPU looks free to other users. With
P0_RESERVE_MIB set, the job allocates that much memory on each of its visible GPUs as its first action and releases
it to PyTorch's caching allocator, which keeps it reserved for the job's own later allocations (the model weights and
activations); nothing is held beyond what the job itself then uses, and the memory returns to the system when the
job ends. Set it below the job's real use (e.g. 30000 MiB for two 7B models in bfloat16 on one GPU).
"""
from __future__ import annotations

import os


def reserve_gpu_memory() -> int:
    """Reserve P0_RESERVE_MIB MiB on every visible GPU; returns the number of GPUs reserved (0 if unset)."""
    mib = int(os.environ.get("P0_RESERVE_MIB", "0") or 0)
    if mib <= 0:
        return 0
    import torch
    if not torch.cuda.is_available():
        return 0
    n = torch.cuda.device_count()
    for i in range(n):
        t = torch.empty(mib * 2 ** 20, dtype=torch.uint8, device=f"cuda:{i}")
        del t                       # back to the caching allocator, still reserved for this process
    print(f"[reserve] {mib} MiB on {n} GPU(s)", flush=True)
    return n
