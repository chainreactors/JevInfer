"""Opt-in D3-Mini text extension. Registration needs only the standard library."""

import math

from fissile.backends.registry import BackendSpec, register_backend
from fissile.models import MLP, ModelProfile, Projection, register_profile
from fissile.providers import ProviderSpec, ResourceSpec, register_provider
from fissile.recipes import Recipe, register_recipe

HIDDEN, INTERMEDIATE, CODES = 2560, 9216, 255
LAYER_TYPES = (
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
) * 8


def _topology():
    projections, mlps, groups = [], [], []
    for i, kind in enumerate(LAYER_TYPES):
        layer = f"layers.{i}."

        def add(name, rows, width=HIDDEN, role="body"):
            key = layer + name
            projections.append(Projection(key, (rows, width), role))
            return key

        if kind == "full_attention":
            groups.append((add("self_attn.q_proj", 8192),))
            for k in ("k", "v"):
                add(f"self_attn.{k}_proj", 1024, role="attention_kv")
            groups.append((add("self_attn.o_proj", HIDDEN, 4096),))
        else:
            groups.append(
                (
                    add("linear_attn.in_proj_qkv", 8192),
                    add("linear_attn.in_proj_z", 4096),
                )
            )
            groups.append((add("linear_attn.out_proj", HIDDEN, 4096),))
            for k in ("a", "b"):
                add(f"linear_attn.in_proj_{k}", 32, role="recurrent_gate")

        mlp = MLP(
            layer + "mlp",
            add("mlp.gate_proj", INTERMEDIATE),
            add("mlp.up_proj", INTERMEDIATE),
            add("mlp.down_proj", HIDDEN, INTERMEDIATE),
        )
        mlps.append(mlp)
        groups.extend((mlp.keys[:2], mlp.keys[2:]))

    projections.append(Projection("readout", (CODES, HIDDEN), "head"))
    profile = ModelProfile(
        "d3-mini-4b-text", tuple(projections), tuple(mlps), 248320, 1536
    )
    return profile, tuple(groups)


PROFILE, GROUPS = _topology()
RECIPE = Recipe(
    "d3-mini-mixed-v1",
    frozenset({PROFILE.name}),
    (
        ("body", "fp4"),
        ("attention_kv", "fp8"),
        ("recurrent_gate", "bf16"),
        ("head", "fp32"),
    ),
    "full-h16-order",
    frozenset({"paired_mlp"}),
)
PROVIDER = ProviderSpec(
    name="d3-mini-gb10-cutlass",
    factory=__name__ + ".provider:Provider",
    profiles=RECIPE.profiles,
    recipes=frozenset({RECIPE.name}),
    capability=(12, 1),
    activation_dtype="bfloat16",
    routes=frozenset(dict(RECIPE.role_routes).values()),
    packed_routes=frozenset({"fp4"}),
    fusions=RECIPE.fusions,
    # The 32-row gates and 255-row readout use dense routes. load_pack checks FP4 alignment.
    alignment=1,
    paired_mlp_max_rows=PROFILE.max_context,
    resources=(ResourceSpec("fp4_gemm_library", "build_receipt"),),
)
BACKEND = BackendSpec(
    "d3-mini-text",
    __name__ + ".backend:open_session",
    frozenset({(PROFILE.name, RECIPE.name, PROVIDER.name)}),
    workload="One unpadded D3-Mini text prompt, normalized over its answer codes",
)
register_profile(PROFILE)
register_recipe(RECIPE)
register_provider(PROVIDER)
register_backend(BACKEND)


def decision(cfg):
    """Input vocabulary IDs in answer-code order, and the native D3 temperature."""
    ids = cfg.get("token_ids")
    codes = cfg.get("codes")
    t = cfg.get("temperature")
    if (
        cfg.get("format_id") != "d3-code-readout-v1"
        or cfg.get("base_model") != "Qwen/Qwen3.5-4B"
        or cfg.get("attention_mode") != "noncausal_full_attention"
        or cfg.get("readout_dtype") != "float32"
        or not isinstance(ids, list)
        or len(ids) != CODES
        or any(type(i) is not int or not 0 <= i < PROFILE.vocab_size for i in ids)
        or len(set(ids)) != CODES
        or not isinstance(codes, list)
        or len(codes) != CODES
        or any(not isinstance(c, str) or not c for c in codes)
        or len(set(codes)) != CODES
        or type(t) not in (float, int)
        or not math.isfinite(t)
        or t <= 0
    ):
        raise ValueError("Expected D3-Mini with 255 distinct codes and FP32 readout")
    return tuple(ids), float(t)


def check_readout_shape(shape):
    if tuple(shape) != (CODES, HIDDEN):
        raise ValueError("Expected the 255 by 2560 D3 readout")


def option_ids(ids, count):
    if type(count) is not int or not 1 <= count <= CODES:
        raise ValueError("Expected 1 to 255 options")
    return tuple(ids[:count])


def check_candidates(ids, candidates):
    if tuple(candidates) != option_ids(ids, len(candidates)):
        raise ValueError("Use the first N answer code IDs in rendered option order")
