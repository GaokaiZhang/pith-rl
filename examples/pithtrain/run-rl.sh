#!/bin/bash
# GRPO on dapo-math-17k with the PithTrain backend. MODEL=qwen3-30b-a3b-base (default) trains
# Qwen3-30B-A3B-Base, MODEL=glm-4.7-flash GLM-4.7-Flash.
# 2 nodes x 8 H200, colocated, PP=2 under DualPipeV, EP=8, trainer resident on the GPU. 512 steps
# of 64 prompts x 8 samples, one optimizer step each, 8k responses, AIME 2024 evaluated every 8 steps.
# TRAIN_NODES=1 trains on one node at PP=2, EP=4. ASYNC=1 trains on one node (PP=2, EP=4) and
# generates on a second. The mesh, optimizer and sequence length are in rl_<model>.py.
#
# The run is resumable. --load and --save name the same directory and the newest step under its
# torch-dcp/ is loaded, so a relaunch continues from the last checkpoint and so does the step
# counter; WANDB_RUN_ID and WANDB_RESUME reattach the same wandb run. A directory without a
# checkpoint starts from the HuggingFace weights training.hf_import_path names in the config.
#
# GLM-4.7-Flash declares a multi-token-prediction layer, which PithTrain trains (--enable-mtp-training)
# and the engines decode with as their EAGLE draft, so every sync hands the trained layer to the draft.
#
# Launch from the root of this repository, inside a SLURM allocation of two nodes:
# srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 examples/pithtrain/slurm_launch.sh
# MODEL=glm-4.7-flash ASYNC=1 srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 examples/pithtrain/slurm_launch.sh

set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

WORKSPACE=${WORKSPACE:?point at the workspace root holding checkpoints/ and datasets/}
MODEL=${MODEL:-qwen3-30b-a3b-base}
ASYNC=${ASYNC:-0}
TRAIN_NODES=${TRAIN_NODES:-2}
case $MODEL in
    qwen3-30b-a3b-base) CFG_MODULE=examples.pithtrain.rl_qwen3_30b_a3b; RUN=qwen3-math ;;
    glm-4.7-flash) CFG_MODULE=examples.pithtrain.rl_glm_4_7_flash; RUN=glm47-math ;;
    *) echo "MODEL=$MODEL: expected qwen3-30b-a3b-base or glm-4.7-flash" >&2; exit 2 ;;
esac
if [ "$ASYNC" = 1 ]; then
    TRAIN_NODES=1
    RUN=$RUN-async
fi
RUN=${RUN_NAME:-$RUN-pithtrain}
PITHTRAIN_CFG=$CFG_MODULE.cfg
if [ "$TRAIN_NODES" = 1 ]; then PITHTRAIN_CFG=$CFG_MODULE.one_node_cfg; fi

declare -A RL_CONFIG
RL_CONFIG[prompt-data]=$WORKSPACE/datasets/dapo-math-17k.jsonl
RL_CONFIG[input-key]=prompt
RL_CONFIG[label-key]=label
RL_CONFIG[apply-chat-template]=true
RL_CONFIG[rm-type]=math
RL_CONFIG[rollout-shuffle]=true
RL_CONFIG[rollout-seed]=42
RL_CONFIG[num-rollout]=${NUM_ROLLOUT:-512}
RL_CONFIG[rollout-batch-size]=64
RL_CONFIG[n-samples-per-prompt]=8
RL_CONFIG[global-batch-size]=512
RL_CONFIG[rollout-max-prompt-len]=512
RL_CONFIG[rollout-max-response-len]=8192
RL_CONFIG[rollout-temperature]=1.0
RL_CONFIG[loss-type]=policy_loss
RL_CONFIG[advantage-estimator]=grpo
RL_CONFIG[kl-coef]=0.0
RL_CONFIG[entropy-coef]=0.0
RL_CONFIG[eps-clip]=0.2
RL_CONFIG[use-dynamic-batch-size]=true
RL_CONFIG[max-tokens-per-gpu]=$((4096 * TRAIN_NODES))
RL_CONFIG[log-probs-chunk-size]=1024
RL_CONFIG[balance-data]=true
RL_CONFIG[clip-grad]=1.0
RL_CONFIG[use-rollout-routing-replay]=true
RL_CONFIG[eval-interval]=8
RL_CONFIG[eval-prompt-data]="aime24 $WORKSPACE/datasets/aime-2024.jsonl"
RL_CONFIG[n-samples-per-eval-prompt]=8
RL_CONFIG[eval-max-prompt-len]=512
RL_CONFIG[eval-max-response-len]=8192
RL_CONFIG[eval-temperature]=1.0
RL_CONFIG[update-weight-transport]=nccl
RL_CONFIG[update-weight-buffer-size]=2147483648
RL_CONFIG[actor-num-nodes]=$TRAIN_NODES
RL_CONFIG[actor-num-gpus-per-node]=8
RL_CONFIG[num-gpus-per-node]=8

declare -A SGLANG_CONFIG
SGLANG_CONFIG[rollout-num-gpus-per-engine]=4
SGLANG_CONFIG[sglang-mem-fraction-static]=0.45
SGLANG_CONFIG[sglang-context-length]=8704
SGLANG_CONFIG[sglang-allow-auto-truncate]=true

# The MTP layer of GLM-4.7-Flash: trained on the last pipeline stage, and the EAGLE draft of the
# engines, which SGLang loads from the same checkpoint. The speculation depth is the model card's.
if [ "$MODEL" = glm-4.7-flash ]; then
    RL_CONFIG[enable-mtp-training]=true
    SGLANG_CONFIG[sglang-speculative-algorithm]=EAGLE
    SGLANG_CONFIG[sglang-speculative-num-steps]=3
    SGLANG_CONFIG[sglang-speculative-eagle-topk]=1
    SGLANG_CONFIG[sglang-speculative-num-draft-tokens]=4
fi

declare -A WANDB_CONFIG
WANDB_CONFIG[use-wandb]=true
WANDB_CONFIG[wandb-project]=pithrl-$MODEL
WANDB_CONFIG[wandb-group]=$RUN
WANDB_CONFIG[disable-wandb-random-suffix]=true

# ASYNC=1 runs the asynchronous variant on two nodes: the trainer on the 8 GPUs of the first,
# two engines on the 8 of the second. The slime fully-async rollout generates while the trainer
# steps, and each new policy is broadcast into the engines over NCCL. 256 requests per engine over 2
# engines is 64 groups in flight, as many as one step trains on. The PPO ratio is taken against the
# behavior log-probs SGLang recorded.
if [ "$ASYNC" = 1 ]; then
    RL_CONFIG[rollout-num-gpus]=8
    RL_CONFIG[rollout-function-path]=slime.rollout.fully_async_rollout.generate_rollout_fully_async
    RL_CONFIG[eval-function-path]=slime.rollout.sglang_rollout.generate_rollout
    RL_CONFIG[sglang-server-concurrency]=256
    RL_CONFIG[use-rollout-logprobs]=true
    SGLANG_CONFIG[sglang-mem-fraction-static]=0.8
else
    RL_CONFIG[colocate]=true
fi

declare -A INFRA_CONFIG
INFRA_CONFIG[train-backend]=pithtrain
INFRA_CONFIG[pithtrain-config]=$PITHTRAIN_CFG
INFRA_CONFIG[load]=$WORKSPACE/checkpoints/$RUN
INFRA_CONFIG[save]=$WORKSPACE/checkpoints/$RUN
INFRA_CONFIG[save-interval]=${SAVE_INTERVAL:-16}
# Colocated on one node, the trainer offloads its state while the engines generate; with two
# training nodes or engines of their own it stays resident on the GPU.
if [ "$TRAIN_NODES" = 2 ] || [ "$ASYNC" = 1 ]; then INFRA_CONFIG[no-offload-train]=true; fi
# The async trainer stays resident and syncs over NCCL, so it can use the expandable-segments
# allocator, which cuts fragmentation on long-response steps. The colocated run cannot: expandable
# segments break the CUDA IPC transport it uses to hand weights to the engines.
if [ "$ASYNC" = 1 ]; then INFRA_CONFIG[train-env-vars]='{"SLIME_ENABLE_EXPANDABLE_SEGMENTS":"1"}'; fi

MAIN_ARGS=()
for cfg in RL_CONFIG SGLANG_CONFIG WANDB_CONFIG INFRA_CONFIG; do
    declare -n ref=$cfg
    for key in "${!ref[@]}"; do
        [[ ${ref[$key]} == true ]] && MAIN_ARGS+=(--$key) || MAIN_ARGS+=(--$key ${ref[$key]})
    done
done

RUNTIME_ENV_JSON="{\"env_vars\": {\"WANDB_RUN_ID\": \"$RUN\", \"WANDB_RESUME\": \"allow\"}}"

export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="$RUNTIME_ENV_JSON" -- python3 train.py "${MAIN_ARGS[@]}"
