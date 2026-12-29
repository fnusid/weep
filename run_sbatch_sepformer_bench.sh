#!/bin/bash
#SBATCH --job-name=bench_sepformer
#SBATCH --partition=pdefault
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --time=2:00:00
#SBATCH --output=/home/sidcs/wesep/slurm_run_logs/bench_sepformer/slurm-%j.out
#SBATCH --error=/home/sidcs/wesep/slurm_run_logs/bench_sepformer/slurm-%j.err

export PATH=/home/sidcs/miniconda3/envs/mtse/bin:$PATH
export PYTHONUNBUFFERED=1

# Mount Turbo only if it is not already mounted on this node (an interactive
# session may be using it), and only unmount what this job mounted.
TURBO=/tmp/sidcs/turbo
MOUNTED_HERE=0
if ! ls $TURBO/sidcs_backup/datasets/LibriMix > /dev/null 2>&1; then
  mkdir -p $TURBO
  sshfs -o IdentityFile=$HOME/.ssh/id_greatlakes,BatchMode=yes,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 \
    sidcs@greatlakes-xfer.arc-ts.umich.edu:/nfs/turbo/coe-profdj $TURBO && MOUNTED_HERE=1
fi
trap '[ $MOUNTED_HERE = 1 ] && fusermount -u $TURBO 2>/dev/null' EXIT
ls $TURBO/sidcs_backup/datasets/LibriMix > /dev/null || { echo "Turbo mount failed"; exit 1; }

cd /home/sidcs/wesep
nvidia-smi -L
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
srun python benchmark_sepformer.py --out /home/sidcs/wesep/results/sepformer_wsj02mix --device cuda
