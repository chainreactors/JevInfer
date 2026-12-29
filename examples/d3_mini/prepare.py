"""Prepare the FP4 groups from unlabeled token IDs, plus references for dense/FP8 weights."""

import argparse
import json
from pathlib import Path

from fissile.config import Config, sha256
from fissile.quantization.calibration import read_calibration
from . import GROUPS, PROFILE, PROVIDER, RECIPE


def write_config(out, library, entries):
    manifest = dict(
        format="fissile-packs-v1",
        profile=PROFILE.name,
        recipe=RECIPE.name,
        complete=True,
        method=RECIPE.preparation_method,
        labels_consumed=False,
        projections=entries,
    )
    with (out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    cfg = dict(
        format="fissile-config-v2",
        profile=PROFILE.name,
        recipe=RECIPE.name,
        kernel_provider=PROVIDER.name,
        manifest="manifest.json",
        artifacts_dir=".",
        report_dir=".",
        resources={"fp4_gemm_library": {"path": str(library.resolve(strict=True))}},
    )
    path = out / "config.json"
    with path.open("x") as f:
        json.dump(cfg, f, indent=2)
    Config.load(path)
    return path


def references(out, model, head):
    from fissile.kernels.packs import weight_hash
    from .model import head_hash

    entries = {}
    for p in PROFILE.projections:
        if RECIPE.route(p) in PROVIDER.packed_routes:
            continue
        digest = (
            head_hash(head)
            if p.key == PROFILE.head
            else weight_hash(model.get_submodule(p.key).weight)
        )
        path = out / (p.key + ".ref")
        with path.open("x") as f:
            json.dump([p.key, p.shape, digest], f)
        entries[p.key] = dict(
            path=path.name,
            shape=p.shape,
            sha256=sha256(path),
            effective_weight_sha256=digest,
        )
    return entries


def prepare(model, calibration, out, library):
    import torch
    from fissile.quantization.moments import collect_moments
    from fissile.quantization.prepare import prepare_moment, prepare_projection
    from .model import attention, encode, load

    rows = read_calibration(calibration, PROFILE)
    if out.exists():
        raise FileExistsError(out)
    if not library.is_file() or not library.with_suffix(".build.json").is_file():
        raise ValueError("Build the CUTLASS library and its receipt first")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(), attention():
        lm, head, _, _ = load(model, calibrating=True)
        modules = dict(lm.named_modules())

        def run():
            for ids in rows:
                encode(lm, torch.tensor([ids], device="cuda", dtype=torch.long))

        moments, _ = collect_moments(modules, GROUPS, run)
        out.mkdir(parents=True)
        entries = references(out, lm, head)
        for group in GROUPS:
            h = moments.pop(group)
            shared = prepare_moment(h)
            for key in group:
                entries[key] = prepare_projection(
                    modules[key].weight,
                    h,
                    out / (key + ".safetensors"),
                    prepared=shared,
                )
            del h, shared
        return write_config(out, library, entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "calibration", "out", "library"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(prepare(**vars(parser.parse_args())))
