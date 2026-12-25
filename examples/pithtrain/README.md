# PithTrain backend

Train Qwen3-30B-A3B-Base or GLM-4.7-Flash with [PithTrain](https://github.com/mlc-ai/pith-train) as the
training backend, on two nodes of eight H200 GPUs under SLURM.

| | |
| :--- | :--- |
| `run-rl.sh` | GRPO on dapo-math-17k, evaluated on AIME 2024; `MODEL=glm-4.7-flash` for GLM-4.7-Flash, `ASYNC=1` for asynchronous RL |
| `rl_qwen3_30b_a3b.py` | the PithTrain config of the Qwen3 run: mesh, optimizer, sequence length |
| `rl_glm_4_7_flash.py` | the same for GLM-4.7-Flash, whose multi-token-prediction layer the run trains |
| `slurm_launch.sh` | forms the ray cluster across the nodes of a SLURM step and runs the example |
| `dcp_to_hf.py` | converts a trained PithTrain checkpoint into a HuggingFace checkpoint |

The PithTrain backend is selected with `--train-backend pithtrain`, and `--pithtrain-config` names a
`PithTrainActorCfg` by dotted path, for example `examples.pithtrain.rl_qwen3_30b_a3b.cfg`. Parallelism,
optimizer and learning-rate schedule live in that config object; batch sizes, step counts and
checkpoint locations come from the usual slime flags.

## 1. Build the environment

Clone PithTrain at the head of [mlc-ai/pith-train#154](https://github.com/mlc-ai/pith-train/pull/154)
(`ff6cad6`, the GLM-4.7-Flash MTP layer this branch trains), then build one virtual environment
holding PithTrain, SGLang 1.0.1 and slime. Run it on a compute node inside a CUDA 13 container, with
git and uv on PATH:

```bash
git clone https://github.com/mlc-ai/pith-train.git ~/pith-train
git -C ~/pith-train fetch origin pull/154/head && git -C ~/pith-train checkout ff6cad6
PITHTRAIN_DIR=~/pith-train bash build_pithtrain.sh   # VENV=<dir> builds it elsewhere than .venv
source .venv/bin/activate
```

SGLang 1.0 refuses its management endpoints (weight updates, pause, memory release) without an admin
key. slime makes one per run and passes it to the engines; `--sglang-admin-api-key` sets your own, for
example the key of external engines.

## 2. Prepare the workspace

The scripts read data and checkpoints from `$WORKSPACE`:

```
$WORKSPACE/
├── checkpoints/
│   ├── qwen3-30b-a3b-base/hf-import/   # HuggingFace weights
│   └── glm-4.7-flash/hf-import/
└── datasets/
    ├── dapo-math-17k.jsonl
    └── aime-2024.jsonl
```

- **Checkpoint**: the HuggingFace weights. A run whose `--load` directory holds no checkpoint yet
  streams them into the model through PithTrain's HF loader (`training.hf_import_path` in the config);
  from the first save on, `--load` resumes the run's own checkpoint.
  ```bash
  hf download Qwen/Qwen3-30B-A3B-Base --local-dir $WORKSPACE/checkpoints/qwen3-30b-a3b-base/hf-import
  hf download zai-org/GLM-4.7-Flash --local-dir $WORKSPACE/checkpoints/glm-4.7-flash/hf-import
  ```
- **Data**:
  ```bash
  hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir $WORKSPACE/datasets
  hf download --repo-type dataset zhuzilin/aime-2024 --local-dir $WORKSPACE/datasets
  ```

## 3. Run

From the repository root, inside a SLURM allocation of two nodes:

```bash
export WORKSPACE=/path/to/workspace
srun --jobid=<id> -N2 --ntasks-per-node=1 --gpus-per-node=8 -W 0 examples/pithtrain/slurm_launch.sh
```

- `MODEL=glm-4.7-flash` trains GLM-4.7-Flash with `--enable-mtp-training`. The engines decode with its
  multi-token-prediction layer as their EAGLE draft (3 steps, top-1, 4 draft tokens, as the model card
  serves it), and every weight sync carries the trained layer to the draft.
- `ASYNC=1` runs asynchronous RL: the trainer on one node, two SGLang engines on the other, generating
  while the trainer steps.
- `TRAIN_NODES=1` trains on one node (PP=2, EP=4) colocated with the engines; launch it with `-N1`.

Runs are resumable: relaunching the same command continues from the newest checkpoint under `--load`.
To serve or evaluate a trained step, convert it with
`python examples/pithtrain/dcp_to_hf.py <torch-dcp/step dir> <out dir> <hf-import dir>`.
