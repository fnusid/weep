#!/bin/bash
#SBATCH --job-name=dpccn_1or2spk
#SBATCH --partition=pdefault
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/home/sidcs/wesep/slurm_run_logs/%x-%j.out
#SBATCH --error=/home/sidcs/wesep/slurm_run_logs/%x-%j.err


# Fine-tune DPCCN on 1- and 2-speaker inputs (train_dpcnn_spkcount.py). Resubmit to resume from last.ckpt.
#   sbatch run_sbatch_train_spkcount.sh        (smoke test: EXTRA="--smoke 20 --max_epochs 1 --ckpt_dir /tmp/..." )

set -o pipefail

[ -f $HOME/mtse.tar.gz ] || { echo "Missing $HOME/mtse.tar.gz (packed mtse env)"; exit 1; }

# ---- 1. Unpack the Python env (node-local disk: /dev/shm/$USER gets wiped when another job of ours ends) ----
ENV=/tmp/$USER/envs/env_$SLURM_JOB_ID
for try in 1 2; do
  mkdir -p $ENV
  tar -xzf $HOME/mtse.tar.gz -C $ENV && [ -x $ENV/mtse/bin/python ] && break
  echo "env unpack failed (try $try) on $(hostname): $(df -h /tmp | tail -1)"
  rm -rf $ENV
done
[ -x $ENV/mtse/bin/python ] || { echo "env unpack failed twice"; exit 1; }
export PATH=$ENV/mtse/bin:$PATH
export PYTHONUNBUFFERED=1

# ---- 2. Mount Turbo ----
# /tmp is shared by all jobs on a node: if another job of ours (e.g. training) already mounted
# Turbo here, reuse it and leave it mounted, instead of unmounting it from under that job.
TURBO=/tmp/sidcs/turbo
mkdir -p $TURBO
OWN_MOUNT=0
if mountpoint -q $TURBO && ls $TURBO/sidcs_backup > /dev/null 2>&1; then
  echo "Turbo already mounted on $(hostname) by another job: reusing it"
else
  fusermount -u $TURBO 2>/dev/null
  sshfs -o IdentityFile=$HOME/.ssh/id_greatlakes,BatchMode=yes,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 \
    sidcs@greatlakes-xfer.arc-ts.umich.edu:/nfs/turbo/coe-profdj $TURBO
  OWN_MOUNT=1
fi

# ---- 3. Clean up when the job ends ----
trap 'rm -rf $ENV; [ "$OWN_MOUNT" = 1 ] && fusermount -u $TURBO 2>/dev/null' EXIT

ls $TURBO/sidcs_backup/datasets/LibriMix > /dev/null || { echo "Turbo mount failed"; exit 1; }
[ -d /home/sidcs/wavlm_single_embedding ] || { echo "Missing /home/sidcs/wavlm_single_embedding (teacher code)"; exit 1; }

echo "node: $(hostname) | job: $SLURM_JOB_ID"
python -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
python -c "import torch; assert torch.cuda.is_available()" || { echo "CUDA not available on $(hostname) (GPU $CUDA_VISIBLE_DEVICES): stopping"; nvidia-smi -L; exit 1; }

cd /home/sidcs/wesep

# ---- 4. Train ----
srun python train_dpcnn_spkcount.py ${EXTRA:-}
