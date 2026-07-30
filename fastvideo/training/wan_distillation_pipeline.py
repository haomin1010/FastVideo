# SPDX-License-Identifier: Apache-2.0
import gc
import os
import sys
from copy import deepcopy

import torch

from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import (
    TextEncoderLoader,
    TokenizerLoader,
)
from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import (FlowMatchEulerDiscreteScheduler)
from fastvideo.pipelines import ForwardBatch
from fastvideo.pipelines.basic.wan.wan_dmd_pipeline import WanDMDPipeline
from fastvideo.pipelines.stages import TextEncodingStage
from fastvideo.training.distillation_pipeline import DistillationPipeline
from fastvideo.utils import is_vsa_available

try:
    vsa_available = is_vsa_available()
except Exception:
    vsa_available = False

logger = init_logger(__name__)


class WanDistillationPipeline(DistillationPipeline):
    """
    A distillation pipeline for Wan that uses a single transformer model.
    The main transformer serves as the student model, and copies are made for teacher and critic.
    """
    _required_config_modules = ["scheduler", "transformer", "vae"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        """Initialize Wan-specific scheduler."""
        self.modules["scheduler"] = FlowMatchEulerDiscreteScheduler(shift=fastvideo_args.pipeline_config.flow_shift)

    def initialize_training_pipeline(self, training_args: TrainingArgs) -> None:
        super().initialize_training_pipeline(training_args)
        if not training_args.log_validation:
            self._initialize_negative_prompt_conditioning(training_args)

    def _initialize_negative_prompt_conditioning(self, training_args: TrainingArgs) -> None:
        """Encode teacher CFG conditioning without requiring validation."""
        from fastvideo.api.sampling_param import SamplingParam

        args_copy = deepcopy(training_args)
        args_copy.inference_mode = True
        args_copy.text_encoder_cpu_offload = True

        model_path = str(training_args.model_path)
        text_encoder = TextEncoderLoader().load(os.path.join(model_path, "text_encoder"), args_copy)
        tokenizer = TokenizerLoader().load(os.path.join(model_path, "tokenizer"), args_copy)
        text_stage = TextEncodingStage(text_encoders=[text_encoder], tokenizers=[tokenizer])

        sampling_param = SamplingParam.from_pretrained(model_path)
        batch = ForwardBatch(
            data_type="video",
            prompt=sampling_param.negative_prompt,
            prompt_embeds=[],
            prompt_attention_mask=[],
        )
        result = text_stage(batch, args_copy)
        self.negative_prompt_embeds = result.prompt_embeds[0]
        self.negative_prompt_attention_mask = result.prompt_attention_mask[0]

        del text_stage, text_encoder, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("Initialized negative-prompt conditioning for teacher CFG")

    def create_training_stages(self, training_args: TrainingArgs):
        """
        May be used in future refactors.
        """
        pass

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        logger.info("Initializing validation pipeline...")
        args_copy = deepcopy(training_args)

        args_copy.inference_mode = True
        validation_pipeline = WanDMDPipeline.from_pretrained(
            training_args.model_path,
            args=args_copy,  # type: ignore
            inference_mode=True,
            loaded_modules={"transformer": self.get_module("transformer")},
            tp_size=training_args.tp_size,
            sp_size=training_args.sp_size,
            num_gpus=training_args.num_gpus,
            pin_cpu_memory=training_args.pin_cpu_memory,
            dit_cpu_offload=True)

        self.validation_pipeline = validation_pipeline


def main(args) -> None:
    logger.info("Starting Wan distillation pipeline...")

    # Create pipeline with original args
    pipeline = WanDistillationPipeline.from_pretrained(args.pretrained_model_name_or_path, args=args)

    args = pipeline.training_args
    # Start training
    pipeline.train()
    logger.info("Wan distillation pipeline completed")


if __name__ == "__main__":
    argv = sys.argv
    from fastvideo.fastvideo_args import TrainingArgs
    from fastvideo.utils import FlexibleArgumentParser
    parser = FlexibleArgumentParser()
    parser = TrainingArgs.add_cli_args(parser)
    parser = FastVideoArgs.add_cli_args(parser)
    args = parser.parse_args()
    main(args)
