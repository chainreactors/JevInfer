# D3-Mini text decisions on GB10

This opt-in example integrates the original [D3-Mini 4B checkpoint](https://huggingface.co/vllm-sr/d3-mini)
with JevInfer's scoring API. Run from the repository root. Importing
`examples.d3_mini` registers one profile, recipe, provider and backend in the
current process. The example is outside the wheel.

D3 uses the Qwen3.5-4B text stack with noncausal softmax attention. The
recurrent layers keep their causal scan. Its input vocabulary has 248,320
tokens, but the last hidden state goes to a separate 255-row FP32 answer
head. For a question with N options, D3 scores the first N rows in rendered
order. The token IDs identify those codes, not row indices into the head.

| Projection | Count | Computation |
|---|---:|---|
| MLP and large attention projections | 184 | NVFP4, GB10 CUTLASS, 32 paired MLPs |
| Full-attention K/V | 16 | FP8 |
| Recurrent gates | 48 | BF16 |
| Answer readout | 1 | FP32 |

The adapter accepts one complete unpadded text prompt of 2 to 1,536 tokens on
SM121. It does not implement generation, multimodal input, permutation
averaging, a KV cache or concurrent use of a session. The compact MLP keeps
only the paired layout, so requests above the paired kernel limit are rejected.

## Prepare

Use the [Torch environment](../../README.md) and CUDA 13 with a CUTLASS source
tree. The local checkpoint must contain the original BF16 model shards,
`config.json`, `decision_config.json` and `readout.safetensors`. The loader
reads the text tensors from safetensors and uses the Transformers Qwen3.5
classes. It does not import Python code from the checkpoint.

Prepare unlabeled calibration rows with the checkpoint's D3 formatter and
tokenizer. Each JSONL object needs an `input_ids` array containing a complete
rendered question including its answer options. Keep calibration data separate
from evaluation inputs. Choose a fresh output directory.

```bash
fissile build-fp4-gemm --output artifacts/d3.so --cutlass-dir "$CUTLASS_DIR"
python -m examples.d3_mini.prepare --model "$D3_MODEL" \
    --calibration "$CALIBRATION_JSONL" --library artifacts/d3.so --out artifacts/d3
```

Preparation collects moments for 128 shared-input groups and applies
`full-h16-order` to the FP4 projections. Each other projection has a small
reference file with its effective weight digest. Keep the source checkpoint
for verification and the dense weights. The generated config records the
absolute library path and expects the adjacent build receipt. Only use
trusted artifacts and locally built libraries.

## Score

Set `D3_MODEL` to the checkpoint directory and `D3_REQUEST` to a local JSON
file containing the rendered `input_ids` and integer `option_count`. Render
with the same model and code order used to prepare the calibration rows.
The following prints one log probability per option.

```python
import json
import os
from pathlib import Path

from examples import d3_mini as d3
from fissile.backends.registry import open_backend

root = Path(os.environ["D3_MODEL"])
request = json.loads(Path(os.environ["D3_REQUEST"]).read_text())
codes, _ = d3.decision(json.loads((root / "decision_config.json").read_text()))
candidates = d3.option_ids(codes, request["option_count"])
coverage = {}
with open_backend(d3.BACKEND.name, "artifacts/d3/config.json", root,
                  report=coverage) as session:
    result = session.score(request["input_ids"], candidates)
    print(result.token_logprobs)
    print(coverage)
```

For repeated scoring, pass `capture=True` to `open_backend`. The first request
warms up and captures its exact length. Other lengths run eagerly. The graph
covers the body only, so the option count may vary. The session owns its model
and releases the original FP4 and FP8 source matrices after binding.
