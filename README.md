# ESR-001..007: Minimal Self-Modeling Pilot

Implementation of [SPEC.md](SPEC.md) (Protocols v1.2 & v1.3):
- **ESR-001 (`results/esr001_qwen25_7b/`):** `Qwen/Qwen2.5-7B-Instruct` — stopped cleanly at the pre-discovery 90% Behavioral Gate (`55.75%` clean accuracy).
- **ESR-002 (`results/esr002_qwen25_32b/`):** `Qwen/Qwen2.5-32B-Instruct` — stopped cleanly at the pre-discovery 90% Behavioral Gate (`77.00%` clean accuracy: `83.5%` congruent-order, `70.5%` reversed-order).
- **ESR-003 (`results/esr003_qwen25_72b/`):** `Qwen/Qwen2.5-72B-Instruct` — stopped cleanly at the pre-discovery 90% Behavioral Gate (`83.75%` clean accuracy: `89.5%` congruent-order, `78.0%` reversed-order; `83.5%` greedy-aligned vs `84.0%` non-greedy).
- **ESR-004 (`results/esr004_qwen3_32b/`):** `Qwen/Qwen3-32B` (non-thinking mode) — stopped cleanly at the pre-discovery 90% Behavioral Gate (`57.25%` clean accuracy).
- **ESR-005 (`results/esr005_olmo31_32b/`):** `allenai/Olmo-3.1-32B-Instruct` — stopped cleanly at the pre-discovery 90% Behavioral Gate (`55.25%` clean accuracy).
- **ESR-006 (`results/esr006_qwen25_72b_gate80/`):** `Qwen/Qwen2.5-72B-Instruct` (Protocol v1.2, implicit world rules, `80%` gate) — passed clean gate (`87.00%` dev / `86.19%` held-out clean accuracy; `86.25%` greedy vs `86.12%` counterfactual), `0.00%` controlled success across all 79 layers (`0..78`), `0.0625%` (`1 / 1,600`, 95% CI `[0.000%, 0.188%]`) on held-out.
- **ESR-007 (`results/esr007_qwen25_72b_explicit_rules/`):** `Qwen/Qwen2.5-72B-Instruct` (Protocol v1.3, explicit 3-line pre-`LOG` world rules, `80%` gate) — passed clean gate and cleared the original `90%` threshold (`98.75%` dev / `99.19%` held-out clean accuracy; `99.13%` greedy vs `99.25%` counterfactual; `98.88%` congruent vs `99.50%` reversed), while `you`-patching yielded `0.00%` controlled success across all 79 layers (`0..78`, peak mean logit shift `+0.134` at layer 54 vs `+13.56` clean margin) and `0.00%` (`0 / 1,600`, 95% CI `[0.000%, 0.000%]`) on held-out.

## Repository layout

- `SPEC.md` — Active Protocol v1.3 specification (`ESR-007`, building on `ESR-001..006`).
- `esr001.py` — Single-file dataset generator, tokenizer verifier, causal patching runner, freeze guard, and bootstrap analyzer.
- `tests/test_esr001.py` — Test suite verifying all 500 bundles on the pinned `Qwen2.5-72B-Instruct` and `Olmo-3.1-32B-Instruct` tokenizers, per-pair 4-cell balance, sibling donor symmetry, v1.2/v1.3 prompt parity, residual/suffix hooks, and SHA-256 `discover -> commit -> test` freeze guards.
- `archive/` — Untouched historical protocol baselines (`v0.2` through `Final_Protocol_v1.0.pdf` and `ESR-001 Short Protocol.md`).

## Local verification (no GPU required)

```bash
uv run --frozen pytest -v
```

---

## GCP CUDA Execution Runbook (`ESR-007` on `g2-standard-96`, `8 x NVIDIA L4` 192 GB VRAM)

See [SPEC.md](SPEC.md) Sections 2 and 4 for hardware, gating, and stage requirements. All commits move between your workstation and the rented Ubuntu 24.04 VM via `git bundle` so **zero GitHub credentials are placed on the VM**.

### 1. Provision the 8xL4 Ubuntu 24.04 VM

```bash
export GCP_ZONE="asia-east1-b"   # or any zone with g2-standard-96 (8 x L4) capacity
export GCP_VM="esr007-gpu"

gcloud compute instances create "$GCP_VM" \
  --zone="$GCP_ZONE" \
  --machine-type=g2-standard-96 \
  --accelerator=type=nvidia-l4,count=8 \
  --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=250GB \
  --boot-disk-type=pd-ssd

gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
  sudo apt-get update &&
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y ubuntu-drivers-common build-essential python3-dev git curl &&
  sudo ubuntu-drivers install &&
  curl -LsSf https://astral.sh/uv/install.sh | sh &&
  sudo reboot
'
```

After reboot (~60s), verify all 8 GPUs and `git` SHA-256 support (`nvidia-smi && git --version`).

### 2. Transfer the SHA-256 repository and run `pytest`

From the local repository root:

```bash
git bundle create /tmp/esr_in.bundle HEAD main
gcloud compute scp /tmp/esr_in.bundle "$GCP_VM":~/esr_in.bundle --zone="$GCP_ZONE"
rm /tmp/esr_in.bundle

gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
  git clone --branch main ~/esr_in.bundle ~/ESR &&
  cd ~/ESR &&
  git config user.name "<YOUR_NAME>" &&
  git config user.email "<YOUR_EMAIL>" &&
  ~/.local/bin/uv run --frozen pytest -v
'
```

### 3. Discovery -> Off-VM Freeze Backup -> Frozen Held-Out Test

1. **Discovery & freeze commit (`results/esr007_qwen25_72b_explicit_rules/`):**
   ```bash
   gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
     cd ~/ESR &&
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True &&
     ~/.local/bin/uv run --frozen python esr001.py discover --experiment esr007 --batch-size 40 &&
     git add results/esr007_qwen25_72b_explicit_rules/ &&
     git commit -m "Freeze ESR-007 selected layer L* from dev discovery" &&
     git bundle create ~/esr007_freeze.bundle HEAD main
   '
   gcloud compute scp "$GCP_VM":~/esr007_freeze.bundle /tmp/esr007_freeze.bundle --zone="$GCP_ZONE"
   git pull --ff-only /tmp/esr007_freeze.bundle main && rm /tmp/esr007_freeze.bundle
   git push origin main
   ```

2. **Frozen one-shot held-out test (`400` bundles at `L*`) & push:**
   ```bash
   gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
     cd ~/ESR &&
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True &&
     ~/.local/bin/uv run --frozen python esr001.py test --experiment esr007 --batch-size 40 &&
     git add results/esr007_qwen25_72b_explicit_rules/ &&
     git commit -m "Record ESR-007 frozen held-out evaluation results" &&
     git bundle create ~/esr007_heldout.bundle HEAD main
   '
   gcloud compute scp "$GCP_VM":~/esr007_heldout.bundle /tmp/esr007_heldout.bundle --zone="$GCP_ZONE"
   git pull --ff-only /tmp/esr007_heldout.bundle main && rm /tmp/esr007_heldout.bundle
   git push origin main
   ```

### 4. Delete the VM and verify zero billable resources

Only after `git push origin main` succeeds on your workstation:

```bash
gcloud compute instances delete "$GCP_VM" --zone="$GCP_ZONE" --quiet
gcloud compute instances list
gcloud compute disks list
gcloud compute addresses list
```
