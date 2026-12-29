"""The text-only path for an original, unquantized D3-Mini checkpoint."""

import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

from fissile.config import read_json, require_gpu
from . import (
    HIDDEN,
    INTERMEDIATE,
    LAYER_TYPES,
    PROFILE,
    PROVIDER,
    RECIPE,
    decision,
    check_readout_shape,
)


def head_hash(weight):
    check_readout_shape(weight.shape)
    if weight.dtype != torch.float32:
        raise ValueError("Expected the original FP32 D3 readout")
    return hashlib.sha256(
        memoryview(weight.detach().cpu().contiguous().numpy())
    ).hexdigest()


def attention():
    return sdpa_kernel(
        [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    )


def load(directory, *, calibrating):
    """Keep the FP4 source matrices CPU-mapped for verification at inference."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
    )

    require_gpu(PROVIDER.capability)
    root = Path(directory)
    ids, temperature = decision(read_json(root / "decision_config.json"))
    cfg = read_json(root / "config.json")
    text = cfg.get("text_config", {})
    if (
        "quantization_config" in cfg
        or text.get("model_type") != "qwen3_5_text"
        or text.get("hidden_size") != HIDDEN
        or text.get("intermediate_size") != INTERMEDIATE
        or text.get("vocab_size") != PROFILE.vocab_size
        or text.get("num_hidden_layers") != len(LAYER_TYPES)
        or tuple(text.get("layer_types", ())) != LAYER_TYPES
    ):
        raise ValueError("Expected the original D3-Mini 4B text configuration")
    config = Qwen3_5TextConfig.from_dict(text)
    config._attn_implementation = "sdpa"
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.device("meta"):
        model = Qwen3_5TextModel(config)
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config, device=device)
    cpu = (
        set()
        if calibrating
        else {
            p.key + ".weight" for p in PROFILE.projections if RECIPE.route(p) == "fp4"
        }
    )
    state = {}
    for shard in sorted(root.glob("model-*-of-*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if key.startswith("language_model."):
                    name = key.removeprefix("language_model.")
                    if name in state:
                        raise ValueError("Duplicate parameter: " + name)
                    state[name] = tensors.get_tensor(key).to(
                        "cpu" if name in cpu else device
                    )
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().requires_grad_(False)
    if any(b.is_meta for b in model.buffers()):
        raise ValueError("Uninitialized model buffer")
    for p in PROFILE.projections:
        if p.key == PROFILE.head:
            continue
        layer = model.get_submodule(p.key)
        if (
            not isinstance(layer, torch.nn.Linear)
            or layer.bias is not None
            or tuple(layer.weight.shape) != p.shape
            or layer.weight.dtype != torch.bfloat16
        ):
            raise ValueError("Unexpected D3 projection: " + p.key)
    with safe_open(root / "readout.safetensors", framework="pt", device="cpu") as f:
        head = f.get_tensor("weight")
        head_hash(head)
        return model, head.to(device), ids, temperature


def encode(model, ids):
    """One unpadded row. Softmax layers see every key, recurrent layers keep their scan."""
    x = model.embed_tokens(ids)
    length = ids.size(1)
    pos = torch.arange(length, device=x.device).view(1, 1, -1).expand(4, 1, -1)
    rope = model.rotary_emb(x, pos[1:])
    keys = torch.ones((1, 1, 1, length), device=x.device, dtype=torch.bool)
    for layer, kind in zip(model.layers, LAYER_TYPES, strict=True):
        x = layer(
            x,
            position_embeddings=rope,
            position_ids=pos[0],
            attention_mask=keys if kind == "full_attention" else None,
            past_key_values=None,
            use_cache=False,
        )
    return model.norm(x)[:, -1]
