"""MPI for independent folds and mapping tasks. Serial execution requires no MPI."""
import os
import socket


class World:
    def __init__(self, mpi=False):
        keys = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE")
        expected = max(int(os.getenv(k, "1")) for k in keys)
        if "SLURM_PROCID" in os.environ and "SLURM_LOCALID" in os.environ and expected == 1:
            expected = int(os.getenv("SLURM_STEP_NUM_TASKS", os.getenv("SLURM_NTASKS", "1")))
        self.comm = None
        self.rank, self.size, self.local_rank = 0, 1, 0
        if mpi or expected > 1 or "PMIX_RANK" in os.environ:
            from mpi4py import MPI
            self.comm = MPI.COMM_WORLD
            self.rank, self.size = self.comm.rank, self.comm.size
            singleton = self.size == 1 and (mpi or "PMIX_RANK" in os.environ)
            if singleton or (expected > 1 and self.size != expected):
                raise RuntimeError(f"Unexpected MPI size {self.size}. Check launcher and mpi4py linkage.")
            local = self.comm.Split_type(MPI.COMM_TYPE_SHARED)
            self.local_rank = local.rank
            local.Free()
        self.host = socket.gethostname()

    @property
    def root(self):
        return self.rank == 0

    def broadcast(self, value):
        return self.comm.bcast(value, root=0) if self.comm else value

    def gather(self, value):
        return self.comm.gather(value, root=0) if self.comm else [value]

    def barrier(self):
        if self.comm:
            self.comm.Barrier()

    def log(self, message):
        if self.root:
            print(message, flush=True)

    def device(self, requested):
        import torch
        if requested == "auto":
            # Tiny full-batch graphs favor the CPU on laptops.
            requested = "cuda" if self.size == 1 and torch.cuda.is_available() else "cpu"
        if requested == "cuda":
            n = torch.cuda.device_count()
            if not n or (n > 1 and self.local_rank >= n):
                raise ValueError("Request one MPI rank per GPU, or use --device cpu")
            idx = self.local_rank if n > 1 else 0
            torch.cuda.set_device(idx)
            return f"cuda:{idx}"
        return requested
