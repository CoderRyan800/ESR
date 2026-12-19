# ESR-001: Minimal Self-Modeling Pilot

Implementation of [SPEC.md](SPEC.md) (Protocol v1.2) on `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`).

## Repository files

- `SPEC.md` — Active Protocol v1.2 specification (adjudicated after Round 1 peer review).
- `esr001.py` — Single-file task generator, tokenizer verifier, causal patching runner, and bootstrap analyzer.
- `tests/test_esr001.py` — Local test suite (verifies all 500 bundles against the real `Qwen2.5-7B-Instruct` tokenizer and tests residual hooks, stage gates, and freeze guards on a tiny `Qwen2ForCausalLM`).
- `ESR-001_Final_Protocol_v1.0.pdf`, `ESR-001 Short Protocol.md`, and `v0.2`–`v0.4` files — Historical baseline artifacts preserved untouched.

## Local verification (no GPU required)

```bash
uv run pytest
uv run python esr001.py verify-tokens
```

## CUDA execution sequence (single GPU, >= 24 GB VRAM recommended)

Note: This repository uses Git's `sha256` object format (`git >= 2.41` recommended on the GPU host).

1. **Smoke check + Behavioral Gate + Discovery (`layers 0..26` on 100 dev bundles):**
   ```bash
   uv run python esr001.py discover
   ```
   *(Automatically runs `smoke` first, halts before discovery patching if the 90% clean behavioral gate fails, and writes `results/smoke.json`, `results/dev_selected_layer_cases.jsonl`, and `results/freeze_manifest.json`.)*

2. **Freeze selected layer `L*` in Git (and push off-machine backup):**
   ```bash
   git add results/smoke.json results/dev_selected_layer_cases.jsonl results/freeze_manifest.json
   git commit -m "Freeze selected layer L* from dev discovery"
   git push origin main
   ```

3. **Run frozen held-out evaluation once (`400` bundles at `L*`):**
   ```bash
   uv run python esr001.py test
   git add results/heldout_cases.jsonl results/heldout_summary.json
   git commit -m "Record held-out ESR-001 v1.2 evaluation results"
   git push origin main
   ```
