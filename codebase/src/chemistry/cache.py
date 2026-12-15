"""Build a shared, direction-aware edit table, partitioned over MPI ranks."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .atom_mapping import AtomMapper
from src.data.dataset import fingerprint


def cached_edits(graphs, equations, directory, world):
    """Each rank maps a strided subset. Only the root accesses the persistent cache."""
    path = directory / f"edits-v1-{fingerprint(graphs, equations)}.npy"
    if world.broadcast(path.is_file() if world.root else None):
        table = np.load(path, allow_pickle=False) if world.root else None
        world.log(f"Reusing {len(equations):,} cached edit vectors per direction")
    else:
        world.log(f"Mapping {len(equations):,} equations on {world.size} rank(s)")
        mapper = AtomMapper(graphs)
        part = np.asarray([mapper.features(r) for r in equations[world.rank::world.size]],
                          dtype=np.float32).reshape(-1, 2, 25)
        parts = world.gather(part)
        table = None
        if world.root:
            table = np.empty((len(equations), 2, 25), dtype=np.float32)
            for rank, rows in enumerate(parts):
                table[rank::world.size] = rows
            directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=directory, delete=False) as tmp:
                np.save(tmp, table, allow_pickle=False)
            Path(tmp.name).replace(path)
    table = world.broadcast(table)
    if table.shape != (len(equations), 2, 25) or not np.isfinite(table).all():
        raise ValueError(f"Invalid edit cache: {path}")
    return table
