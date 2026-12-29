"""One D3 model owned by the scoring session. No modifications to a caller's model."""

from contextlib import contextmanager

import torch

from fissile.backends.contracts import Score
from fissile.config import contained
from fissile.kernels.packs import load_pack
from fissile.runtime.mixed import MixedRuntime
from . import PROFILE, check_candidates
from .model import attention, encode, head_hash, load


class Runtime(MixedRuntime):
    def check(self, key, weight):
        if key != PROFILE.head:
            return super().check(key, weight)
        # The core hash helper accepts only BF16. Verify the exact FP32 bytes.
        meta = self.metadata[key]
        if key in self.calls or head_hash(weight) != meta["effective_weight_sha256"]:
            raise ValueError("Duplicate or mismatched D3 readout")
        self.calls[key] = 0
        self.routes[key] = self.expected_routes[key]
        return meta

    def pack(self, key, weight):
        meta = self.check(key, weight)
        return load_pack(
            contained(self.config.artifacts_dir, meta["path"]), meta, device="cuda"
        )


def bind(runtime, model, head):
    for group in runtime.plan.fused_mlps:
        weights = [model.get_submodule(k).weight for k in group.keys]
        model.get_submodule(group.prefix).forward = runtime.mlp(
            group.prefix, *weights, long_silu="torch"
        )
    for key, route in runtime.expected_routes.items():
        if key == PROFILE.head:
            continue
        module = model.get_submodule(key)
        if key not in runtime.calls:
            module.forward = runtime.projection(key, module.weight)
        if route in ("fp4", "fp8"):
            # Already checked and bound. Drop the original storage.
            module.weight = torch.nn.Parameter(
                torch.empty_like(module.weight, device="meta"), requires_grad=False
            )
    return runtime.projection(PROFILE.head, head)


class Session:
    def __init__(self, runtime, model, read, codes, temperature, capture):
        self.runtime, self.model, self.read = runtime, model, read
        self.codes, self.temperature = codes, temperature
        self.capture = capture
        self.graph = None

    def _capture(self, ids):
        self.static = ids.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                before = self.runtime.calls.copy()
                encode(self.model, self.static)
                self.runtime.validate_counts(before, head=0, body=1)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        before = self.runtime.calls.copy()
        with torch.cuda.graph(graph, stream=stream):
            self.hidden = encode(self.model, self.static)
        self.runtime.validate_counts(before, head=0, body=1)
        self.graph = graph

    def score(self, input_ids, candidate_token_ids):
        check_candidates(self.codes, candidate_token_ids)
        ids = torch.tensor([input_ids], device="cuda", dtype=torch.long)
        if self.capture and self.graph is None:
            self._capture(ids)
        before = self.runtime.calls.copy()
        if self.graph is not None and ids.shape == self.static.shape:
            self.static.copy_(ids)
            self.graph.replay()
            last = self.hidden
        else:
            last = encode(self.model, ids)
        logits = self.read(last)[0, : len(candidate_token_ids)] / self.temperature
        self.runtime.validate_pass(before)
        return Score(tuple(logits.log_softmax(-1).tolist()), len(input_ids))


@contextmanager
def open_session(config, model, *, capture=False, report=None):
    with torch.inference_mode(), attention():
        runtime = Runtime(config)
        lm, head, codes, temperature = load(model, calibrating=False)
        read = bind(runtime, lm, head)
        coverage = runtime.validate_coverage()
        if report is not None:
            report.update(
                {
                    k: coverage[k]
                    for k in (
                        "routes",
                        "effective_weight_identities_verified",
                        "full_projection_coverage",
                    )
                }
            )
        session = Session(runtime, lm, read, codes, temperature, capture)
        try:
            yield session
        finally:
            session.graph = session.hidden = session.static = None
            session.read = session.model = session.runtime = None
