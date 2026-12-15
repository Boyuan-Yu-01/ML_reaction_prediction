#!/usr/bin/env bash
#SBATCH --job-name=reaction-gnn
#SBATCH --nodes=2
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=5
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out

# Submit from codebase/ after activating Python and loading the site MPI.
# Example: sbatch run_cluster.slurm both
set -eu
cd "$SLURM_SUBMIT_DIR"
method=${1:-both}
export MPLCONFIGDIR="${TMPDIR:-/tmp}/reaction-mpl-$SLURM_JOB_ID"
export PYTHONUNBUFFERED=1
python_bin=$(command -v python)

# Use your site's matching Slurm MPI plugin, e.g. --export=ALL,MPI_PLUGIN=pmi2.
srun --mpi="${MPI_PLUGIN:-pmix}" "$python_bin" run.py --mpi --device cpu \
     --threads "$SLURM_CPUS_PER_TASK" --method "$method" \
     --output-dir "outputs/slurm-$SLURM_JOB_ID" --cache-dir "datasets/slurm-$SLURM_JOB_ID"
