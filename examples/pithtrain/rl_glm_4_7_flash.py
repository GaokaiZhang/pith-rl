"""
GLM-4.7-Flash GRPO at PP=2: EP=8 on two nodes of eight H200s, EP=4 on one.

Named to --pithtrain-config as examples.pithtrain.rl_glm_4_7_flash.cfg to train on two nodes and as
examples.pithtrain.rl_glm_4_7_flash.one_node_cfg to train on the 8 GPUs of one node.

The config.json of the checkpoint declares one multi-token-prediction layer (num_nextn_predict_layers),
so PithTrain builds it on the last stage and the run needs --enable-mtp-training; the layer's weights
reach the engines' EAGLE draft at every sync. The sequence length bounds one packed micro-batch, as in
rl_qwen3_30b_a3b.py: keep it in step with --sglang-context-length.
"""

import os
from functools import partial
from pathlib import Path

from pithtrain.modules.training import make_constant_scheduler

from slime.backends.pithtrain_utils.config import PithTrainActorCfg

from .rl_qwen3_30b_a3b import make_adamw_optimizer


def make_cfg(expert_parallel_size: int) -> PithTrainActorCfg:
    """
    The RL config at PP=2 and the given expert parallelism, which the training GPU count bounds.
    """
    cfg = PithTrainActorCfg()
    cfg.distributed.pipeline_parallel_size = 2
    cfg.distributed.expert_parallel_size = expert_parallel_size
    training = cfg.training
    training.model = Path(os.environ.get("WORKSPACE", "workspace"), "checkpoints/glm-4.7-flash/hf-import")
    training.hf_import_path = training.model
    training.optimizer = partial(make_adamw_optimizer, weight_decay=0.1)
    training.scheduler = make_constant_scheduler
    training.lr = 1.0e-6
    training.sequence_length = 8704
    return cfg


cfg = make_cfg(expert_parallel_size=8)
one_node_cfg = make_cfg(expert_parallel_size=4)
