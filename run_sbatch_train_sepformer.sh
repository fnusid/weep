#!/bin/bash
#SBATCH --job-name=train_sepformer
#SBATCH --partition=pdefault
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --mem=128GB
#SBATCH --time=72:00:00
#SBATCH --output=/home/sidcs/wesep/slurm_run_logs/train_sepformer/slurm-%j.out
#SBATCH --error=/home/sidcs/wesep/slurm_run_logs/train_sepformer/slurm-%j.err
# Multi-GPU: set --ntasks-per-node=N and --gres=gpu:N, and pass --devices N below
# (Lightning DDP picks up the srun tasks).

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
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable on this node'; print('gpu:', torch.cuda.get_device_name(0))" || exit 1

OUT=/tmp/sidcs/turbo/sidcs_backup/model_ckpts/sepformer_ft_libri2mix_ovl50to80
srun python train_sepformer.py --out $OUT --devices 1 --batch_size 4 --seg_sec 4 --epochs 50 --num_workers 16
