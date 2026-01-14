#!/bin/bash
#SBATCH --job-name=dl
#SBATCH --time=4-00:00:00
#SBATCH --nodes=1
#SBATCH --exclude=r16-11,r16-12,r16-13,r16-14
#SBATCH --gres=gpu:hopper:1,storage:local:120G,storage:lustre:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=950G
#SBATCH -p lem-gpu
#SBATCH --verbose
#SBATCH --output=job_logs/job-%j.out
#SBATCH --error=job_logs/job-%j.err

echo "SLURM_JOB_ID $SLURM_JOB_ID"
echo "START TIME: $(date)"

export NUM_CPUS_PER_NODE=16
export NUM_GPUS_PER_NODE=1
export NUM_NODES=1

cd $TMPDIR_LOCAL
mkdir -p .cache/pip
mkdir -p .cache/huggingface/datasets
mkdir -p .cache/triton/.cache
mkdir -p .cache/triton/.dump
mkdir -p .cache/vllm
mkdir -p .cache/lm_eval
mkdir -p wandb/cache
mkdir -p wandb/config

export PIP_CACHE_DIR=$TMPDIR_LOCAL/.cache/pip

export LM_HARNESS_CACHE_PATH=$TMPDIR_LOCAL/.cache/lm_eval

export TRITON_HOME=$TMPDIR_LOCAL/.cache/triton
export TRITON_CACHE_DIR=$TMPDIR_LOCAL/.cache/triton/.cache
export TRITON_DUMP_DIR=$TMPDIR_LOCAL/.cache/triton/.dump

export HF_HOME=$TMPDIR_LOCAL/.cache/huggingface
export HF_DATASETS_CACHE=$TMPDIR_LOCAL/.cache/huggingface/datasets

export WANDB_DIR=$TMPDIR_LOCAL/wandb
export WANDB_CACHE_DIR=$TMPDIR_LOCAL/wandb/cache
export WANDB_CONFIG_DIR=$TMPDIR_LOCAL/wandb/config


export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=9901

echo "LS everything!"
echo "LS TMPDIR_LUSTRE!"
ls $TMPDIR_LUSTRE

echo "LS TMPDIR_LOCAL!"
ls $TMPDIR_LOCAL

node=$( scontrol show hostnames $SLURM_JOB_NODELIST )
node_array=($(echo "$node" | tr '
' '
'))
printf "%s slots=$NUM_GPUS_PER_NODE
" "${node_array[@]}" > /lustre/pd03/hpc-tomasznaskret-1743501581/dpihulski/studia_deep_learning/hostfile
cat /lustre/pd03/hpc-tomasznaskret-1743501581/dpihulski/studia_deep_learning/hostfile



srun apptainer exec --nv --no-home \
  --mount type=bind,src=$TMPDIR_LOCAL,dst=$TMPDIR_LOCAL \
  --mount type=bind,src=$TMPDIR_LUSTRE,dst=$TMPDIR_LUSTRE \
  --bind /lustre/pd03/hpc-tomasznaskret-1743501581/dpihulski/studia_deep_learning:$TMPDIR_LUSTRE/mount \
  /home/$USER/dp_storage/images/universal_1.sif \
  bash -c "



# Add user local bin to PATH to avoid warnings
export PATH=\$HOME/.local/bin:\$PATH

# Fix CUDA library linking
ln -sf /.singularity.d/libs /usr/local/cuda/compat/lib 2>/dev/null || true



# Set up library paths
export LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/lib/python3.10/dist-packages/torch_tensorrt/lib:/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda-12/lib64
cd \$TMPDIR_LUSTRE/mount
export PYTHONPATH=.
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

echo \"MASTER_ADDR: $MASTER_ADDR\"
echo \"MASTER_PORT: $MASTER_PORT\"
echo \"NUM_NODES: $NUM_NODES\"
echo \"NUM_GPUS_PER_NODE: $NUM_GPUS_PER_NODE\"
echo \"SLURM_PROCID: \$SLURM_PROCID\"
echo \"SLURM_NODEID: \$SLURM_NODEID\"

PYTHONUNBUFFERED=1 \
PYTHONPATH=. \
python3 src/training.py \
  --model_name meta-llama/Llama-3.2-1B-Instruct \
  --tokenizer_name meta-llama/Llama-3.2-1B-Instruct \
  --dataset_name openai/gsm8k \
  --job_id $SLURM_JOB_ID


"

echo "END TIME: $(date)"
