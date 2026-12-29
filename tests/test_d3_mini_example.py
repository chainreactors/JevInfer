"""CPU checks for the opt-in D3 example. No checkpoint or prompt is required."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

from examples import d3_mini as d3
from examples.d3_mini.prepare import write_config
from fissile.backends.registry import get_backend
from fissile.config import Config, sha256
from fissile.recipes import ExecutionPlan


class D3Example(unittest.TestCase):
    def test_opt_in_and_cpu_only(self):
        code = """
import sys
from fissile.backends.registry import BACKENDS
from fissile.models import DEFAULT_PROFILE
before = set(BACKENDS)
from examples import d3_mini as d
assert set(BACKENDS) - before == {d.BACKEND.name}
assert d.PROFILE.name != DEFAULT_PROFILE
assert not {'torch','transformers','triton','cutlass'} & sys.modules.keys()
"""
        subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )

    def test_plan_and_shared_inputs(self):
        plan = ExecutionPlan(d3.PROFILE, d3.RECIPE)
        self.assertEqual(
            Counter(plan.routes.values()), dict(fp4=184, fp8=16, bf16=48, fp32=1)
        )
        self.assertEqual(len(plan.fused_mlps), 32)
        self.assertEqual(d3.PROFILE.shapes()[d3.PROFILE.head], [255, 2560])
        self.assertEqual(d3.PROFILE.vocab_size, 248320)
        self.assertEqual(len(d3.GROUPS), 128)
        self.assertCountEqual(
            [k for group in d3.GROUPS for k in group],
            [k for k, r in plan.routes.items() if r == "fp4"],
        )
        for group in d3.GROUPS:
            self.assertEqual(len({d3.PROFILE.shapes()[k][1] for k in group}), 1)
        self.assertEqual(plan.routes["layers.3.self_attn.v_proj"], "fp8")
        self.assertEqual(plan.routes["layers.2.linear_attn.in_proj_b"], "bf16")
        self.assertIn(
            ("layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.in_proj_z"),
            d3.GROUPS,
        )
        self.assertIn(plan.fused_mlps[0].keys[:2], d3.GROUPS)
        d3.PROVIDER.validate(plan, capability=(12, 1))
        with self.assertRaises(ValueError):
            d3.PROVIDER.validate(plan, capability=(8, 9))
        self.assertNotIn(
            (d3.PROFILE.name, d3.RECIPE.name, d3.PROVIDER.name),
            get_backend("torch").combinations,
        )

    def test_manifest_covers_nonpacked_projections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = root / "test-library"
            lib.write_bytes(b"test")
            lib.with_suffix(".build.json").write_text(
                json.dumps({"library_sha256": sha256(lib)})
            )
            entries = {}
            for p in d3.PROFILE.projections:
                path = root / (p.key + ".ref")
                path.write_bytes(p.key.encode())
                entries[p.key] = dict(
                    path=path.name,
                    shape=p.shape,
                    sha256=sha256(path),
                    effective_weight_sha256="0" * 64,
                )
            config = write_config(root, lib, entries)
            cfg = Config.load(config)
            d3.BACKEND.validate(cfg)
            self.assertEqual(cfg.plan.routes[d3.PROFILE.head], "fp32")
            (root / entries[d3.PROFILE.head]["path"]).write_text("changed")
            with self.assertRaisesRegex(ValueError, "readout"):
                Config.load(config)

    def test_readout_shape(self):
        # ModelProfile.shapes() emits JSON lists, torch.Size compares like a tuple.
        d3.check_readout_shape((255, 2560))
        d3.check_readout_shape([255, 2560])
        for shape in [(2560, 255), (1, 255, 2560), (248320, 2560)]:
            with self.assertRaises(ValueError):
                d3.check_readout_shape(shape)

    def test_code_order(self):
        ids = tuple(range(50, 305))
        self.assertEqual(d3.option_ids(ids, 255), ids)
        self.assertEqual(d3.option_ids(ids, 3), (50, 51, 52))
        for n in (True, 0, 256, -1, 1.5):
            with self.assertRaises(ValueError):
                d3.option_ids(ids, n)
        for c in [(51, 50), (50, 52), (), ids + (305,)]:
            with self.assertRaises(ValueError):
                d3.check_candidates(ids, c)

    def test_decision_config(self):
        cfg = dict(
            format_id="d3-code-readout-v1",
            base_model="Qwen/Qwen3.5-4B",
            attention_mode="noncausal_full_attention",
            readout_dtype="float32",
            temperature=1.0,
            token_ids=list(range(255)),
            codes=[str(i) for i in range(255)],
        )
        self.assertEqual(d3.decision(cfg), (tuple(range(255)), 1.0))
        for key, value in [
            ("base_model", "another"),
            ("attention_mode", "causal"),
            ("readout_dtype", "bfloat16"),
            ("temperature", 0),
            ("temperature", float("nan")),
            ("token_ids", [0] * 255),
            ("token_ids", list(range(254)) + [248320]),
            ("token_ids", [True] + list(range(1, 255))),
            ("codes", ["A"] * 255),
            ("format_id", "other"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                d3.decision({**cfg, key: value})

    def test_paired_mlp_removes_padding_after_both_gemms(self):
        # Model just the leading row dimension. Keep this runnable without CUDA or Torch.
        from runpy import run_path
        from types import SimpleNamespace
        from unittest.mock import patch

        class Rows:
            def __init__(self, count):
                self.count = count

            def __len__(self):
                return self.count

            def __getitem__(self, key):
                return Rows(len(range(self.count)[key]))

            def contiguous(self):
                return self

        modules = {
            "torch": SimpleNamespace(),
            "fissile.providers.gb10_cutlass": SimpleNamespace(
                GB10CutlassProvider=object
            ),
            "fissile.kernels.fp4_gemm": SimpleNamespace(CutlassFP4Gemm=object),
            "fissile.kernels.paired_glu": SimpleNamespace(
                RegisterPairedGLU=object, pair_weights=lambda g, u: (g, u)
            ),
        }
        with patch.dict(sys.modules, modules):
            provider = run_path(str(Path(d3.__file__).with_name("provider.py")))[
                "Provider"
            ]
            inputs = []

            def activate(route, x):
                inputs.append(len(x))
                return (Rows((len(x) + 15) // 16 * 16),)

            mock = SimpleNamespace(
                paired_max_rows=1536,
                paired_kernel=SimpleNamespace(
                    prepare=lambda a, p: (lambda: a[0], None)
                ),
                _activation=activate,
                _fp4_matmul=lambda a: a,
            )
            apply = provider.mlp(mock, (None, None, ()), long_silu="torch")
            for n in (2, 128, 150, 1536):
                self.assertEqual(len(apply(Rows(n))), n)
                self.assertEqual(inputs[-2:], [n, n])
            with self.assertRaises(ValueError):
                apply(Rows(1537))
