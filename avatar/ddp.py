"""Training one model on several GPUs (data parallel), without the DDP wrapper: every GPU runs its own batch,
then the gradients are averaged over the GPUs (one all-reduce per parameter group) before the optimiser step.
This is robust to our training steps calling the model several times (unroll) before one backward.

    torchrun --nproc_per_node=4 step3.py ...          # inside the container; plain `python step3.py` = 1 GPU
"""
import os

import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class Dist:
    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local = int(os.environ.get("LOCAL_RANK", "0"))
        if self.world > 1:
            torch.cuda.set_device(self.local)
            dist.init_process_group("nccl")
        self.dev = f"cuda:{self.local}" if self.world > 1 else "cuda"
        self.main = self.rank == 0

    def broadcast_params(self, *modules):
        """Same starting weights everywhere (rank 0's)."""
        if self.world > 1:
            for m in modules:
                for t in list(m.parameters()) + list(m.buffers()):
                    dist.broadcast(t.data, 0)

    def average_grads(self, params):
        if self.world == 1:
            return
        gs = [p.grad for p in params if p.grad is not None]
        if not gs:
            return
        flat = _flatten_dense_tensors(gs)
        dist.all_reduce(flat)
        flat /= self.world
        for g, f in zip(gs, _unflatten_dense_tensors(flat, gs)):
            g.copy_(f)

    def agree(self, flag: bool, op="min") -> bool:
        """All ranks take the same decision (min: all must say yes; max: any says yes; rank0: rank 0 decides)."""
        if self.world == 1:
            return flag
        t = torch.tensor([1.0 if flag else 0.0], device=self.dev)
        if op == "rank0":
            dist.broadcast(t, 0)
        else:
            dist.all_reduce(t, op=dist.ReduceOp.MIN if op == "min" else dist.ReduceOp.MAX)
        return bool(t.item() > 0.5)

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()
