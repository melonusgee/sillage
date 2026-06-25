from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Topology:
    rank: int
    world_size: int
    local_rank: int

    @property
    def primary(self) -> bool:
        return self.rank == 0


def survey() -> Topology:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    return Topology(rank=rank, world_size=world, local_rank=local)


def enter(backend: str = "nccl") -> Topology:
    topo = survey()
    if topo.world_size > 1 and not dist.is_initialized():
        chosen = backend if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=chosen, rank=topo.rank, world_size=topo.world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(topo.local_rank)
    return topo


def leave() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def fold(value: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / float(survey().world_size)
    return value
