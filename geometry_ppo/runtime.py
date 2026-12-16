import os
from datetime import timedelta
import torch
import torch.distributed as dist


class World:
    """One local policy per process, with explicit gradient sums after accumulation."""
    def __init__(self, tiny):
        self.size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        if tiny:
            torch.set_num_threads(1)
            self.device = torch.device("cpu")
        else:
            local = int(os.environ.get("LOCAL_RANK", "0"))
            if not torch.cuda.is_available():
                raise RuntimeError("The A30 profile needs CUDA. Use configs/smoke.json on CPU.")
            torch.cuda.set_device(local)
            self.device = torch.device("cuda", local)
        if self.size > 1:
            dist.init_process_group("gloo" if tiny else "nccl", timeout=timedelta(hours=2))

    def sum(self, tensor):
        if self.size > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    @torch.no_grad()
    def broadcast_parameters(self, params):
        if self.size > 1:
            for p in params:
                dist.broadcast(p, src=0)

    def sync_gradients(self, params):
        if self.size == 1:
            return
        gradients = [p.grad for p in params]
        if any(g is None for g in gradients):
            raise RuntimeError("Missing trainable gradient")
        flat = torch.cat([g.reshape(-1) for g in gradients])
        self.sum(flat)
        for g, chunk in zip(gradients, flat.split([g.numel() for g in gradients])):
            g.copy_(chunk.view_as(g))

    def gather(self, data):
        if self.size == 1:
            return data
        out = [None] * self.size if self.rank == 0 else None
        dist.gather_object(data, out, dst=0)
        return [r for part in out for r in part] if out else []

    def barrier(self):
        if self.size > 1:
            dist.barrier()

    def close(self):
        if self.size > 1:
            dist.destroy_process_group()
