from pathlib import Path
import sys

from src.model import get_model_path
from src.util import get_model_device_map
import torch

from transformers import AutoConfig

KIVI_K_BITS = 4
KIVI_V_BITS = 4
KIVI_GROUP_SIZE = 128 # MAX SIZE IS 128
KIVI_RESIDUAL_LENGTH = 128

# KIVI's model files use imports such as ``from quant.new_pack import ...``.
# When loaded as ``KIVI.models.*`` from the project root, the KIVI source root
# is otherwise absent from sys.path. Add only the vendored KIVI directory so
# these imports resolve to this checkout's implementation.
_KIVI_ROOT = str(Path(__file__).resolve().parent / "KIVI")
if _KIVI_ROOT not in sys.path:
    sys.path.insert(0, _KIVI_ROOT)


def _configure_kivi(model, config):
    """Set this repository's KIVI defaults and validate cache tensor geometry."""
    config.k_bits = KIVI_K_BITS
    config.v_bits = KIVI_V_BITS
    # SmolLM2 has a 64-wide value head. KIVI's packer groups along that
    # dimension, so the wrapper's 128 default cannot be reshaped. Group size
    # 64 is supported by the included CUDA kernel and KIVI examples.
    config.group_size = 64 if model == "smollm2" else KIVI_GROUP_SIZE
    config.residual_length = KIVI_RESIDUAL_LENGTH

    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        heads = getattr(config, "num_attention_heads", None)
        hidden = getattr(config, "hidden_size", None)
        if not heads or not hidden or hidden % heads:
            raise ValueError("Cannot determine attention head dimension for KIVI")
        head_dim = hidden // heads
    if head_dim % config.group_size:
        raise ValueError(
            f"KIVI value-cache group size {config.group_size} must divide head_dim {head_dim}; "
            "refusing to pad or otherwise change KIVI cache semantics"
        )
    if config.residual_length % config.group_size:
        raise ValueError(
            f"KIVI residual_length {config.residual_length} must be divisible by "
            f"group_size {config.group_size}"
        )
    if config.k_bits not in (2, 4) or config.v_bits not in (2, 4):
        raise ValueError("Included KIVI CUDA cache kernels support 2-bit or 4-bit K/V")
    return config

def get_kivi_eval_model(device, tokenizer, model, model_size, gpu_count=1, gpu_start_idx=0, do_eval=False):
    config = AutoConfig.from_pretrained(get_model_path(model, model_size),)
    config = _configure_kivi(model, config)

    device_map = get_model_device_map(
        model,
        gpu_count,
        config.num_hidden_layers,
        gpu_start_idx,
    )

    match model:
        case "llama" | "llama2" | "smollm2":
            if do_eval:
                from KIVI.models.llama_kivi_eval import LlamaForCausalLM_KIVI_eval as LlamaModelKIVI
            else:
                from KIVI.models.llama_kivi import LlamaForCausalLM_KIVI as LlamaModelKIVI
            config.use_flash = False

            return LlamaModelKIVI.from_pretrained(
                get_model_path(model, model_size),
                config=config,
                torch_dtype=torch.float16,
                device_map=device_map,
            )
        case "opt":
            if do_eval:
                from KIVI.models.opt_kivi_eval import OPTForCausalLM_KIVI_eval as OPTModelKIVI
            else:
                from KIVI.models.opt_kivi import OPTForCausalLM_KIVI as OPTModelKIVI
            config._attn_implementation = "eager"

            return OPTModelKIVI.from_pretrained(
                    get_model_path(model, model_size),
                    config=config,
                    torch_dtype=torch.float16,
                    device_map=device_map,
                )
        case "mistral":
            if do_eval:
                from KIVI.models.mistral_kivi_eval import MistralForCausalLM_KIVI_eval as MistralModelKIVI
            else:
                from KIVI.models.mistral_kivi import MistralForCausalLM_KIVI as MistralModelKIVI
            config.use_flash = False

            return MistralModelKIVI.from_pretrained(
                get_model_path(model, model_size),
                config=config,
                torch_dtype=torch.float16,
                device_map=device_map,
            )
        case "mixtral":
            if do_eval:
                from KIVI.models.mixtral_kivi_eval import MixtralForCausalLM_KIVI_eval as MistralModelKIVI
            else:
                from KIVI.models.mixtral_kivi import MixtralForCausalLM_KIVI as MistralModelKIVI
            config._attn_implemenmtation = "eager"

            return MistralModelKIVI.from_pretrained(
                get_model_path(model, model_size),
                config=config,
                torch_dtype=torch.float16,
                device_map=device_map,
            )
        case _:
            raise ValueError(f"Model {model} not supported.")

def get_kivi_model(device, tokenizer, model, model_size, gpu_count=1, gpu_start_idx=0):
    pass

def kivi_main(args, model, tokenizer, device, runner):
    runner(args, model, tokenizer, device)
