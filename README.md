# ESR-001..003: Minimal Self-Modeling Pilot

Implementation of [SPEC.md](SPEC.md) (Protocol v1.2):
- **ESR-001 (`results/esr001_qwen25_7b/`):** Completed on `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`); passed all instrument/formatting smoke checks (`0.0` hook diff, `99.996%` two-word probability mass) and stopped cleanly at the pre-discovery 90% Behavioral Gate (`55.75%` clean accuracy).
- **ESR-002 (`results/esr002_qwen25_32b/`):** Completed on `Qwen/Qwen2.5-32B-Instruct` (`5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`); passed all smoke checks (`0.0` hook diff, `99.9997%` two-word probability mass) and stopped cleanly at the pre-discovery 90% Behavioral Gate (`77.00%` clean accuracy: `80.0%` greedy-aligned, `74.0%` non-greedy, `83.5%` congruent-order, `70.5%` reversed-order).
- **ESR-003 (`results/esr003_qwen25_72b/`):** Versioned 72B scale follow-on running the identical Protocol v1.2 harness on `Qwen/Qwen2.5-72B-Instruct` (`495f39366efef23836d0cfae4fbe635880d2be31`, 80 layers `0..79`, `bfloat16` across `8 x NVIDIA L4` 192 GB VRAM).

## Repository layout

- `SPEC.md` — Active Protocol v1.2 specification (adjudicated after Round 1 and Round 2 peer reviews).
- `esr001.py` — Single-file dataset generator, tokenizer verifier, causal patching runner, freeze guard, and bootstrap analyzer.
- `tests/test_esr001.py` — Test suite (verifies all 500 bundles against the real `Qwen2.5-7B-Instruct` tokenizer, per-pair 4-cell balance, sibling donor symmetry, scoring truth tables, residual hooks, and full SHA-256 `discover -> commit -> test` freeze guards).
- `archive/` — Untouched historical protocol baselines (`v0.2` through `Final_Protocol_v1.0.pdf` and `ESR-001 Short Protocol.md`).

## Local verification (no GPU required)

```bash
uv run --frozen pytest -v
```

---

## Step-by-Step GCP CUDA Execution Guide (ESR-003: `g2-standard-96` `8 x NVIDIA L4` 192 GB VRAM)

This workflow uses an **NVIDIA L4 (24 GB VRAM, `bfloat16`)** VM (`g2-standard-4`, ~$0.70/hr; expected runtime < 10 minutes, < $0.20 total) on **Ubuntu 24.04** (which ships `git 2.43+` with full `sha256` repo support) and transfers the repository via `git bundle` so **zero GitHub credentials are placed on the rented VM**.

### 1. One-time GCP setup on your Mac

1. Install Google Cloud CLI if not already installed:
   ```bash
   brew install --cask gcloud-cli
   ```
2. Sign in and select (or create) a billing-enabled GCP project:
   ```bash
   gcloud auth login
   gcloud projects list
   gcloud config set project YOUR_PROJECT_ID
   gcloud services enable compute.googleapis.com
   ```
3. Check GPU quota (`NVIDIA_L4_GPUS` >= 1 in a region such as `us-central1`, `us-east1`, or `us-west1`):
   - Open **GCP Console -> IAM & Admin -> Quotas & System Limits**, filter by `NVIDIA_L4_GPUS` (or `GPUs (all regions)`), and confirm limit >= 1. *(If 0, request `1`—L4 single-GPU quota approvals are typically automated within minutes; alternatively use `n1-standard-4` with `nvidia-tesla-t4`? Note: prefer **L4** or **A100** because T4 lacks native `bfloat16` TensorCores.)*

### 2. Launch the single-GPU Ubuntu 24.04 VM

```bash
export GCP_ZONE="us-central1-a"   # or us-east1-b / us-west1-a where L4 is available
export GCP_VM="esr001-gpu"

gcloud compute instances create "$GCP_VM" \
  --zone="$GCP_ZONE" \
  --machine-type=g2-standard-96 \
  --accelerator=type=nvidia-l4,count=8 \
  --maintenance-policy=TERMINATE \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=250GB \
  --boot-disk-type=pd-ssd
```

Wait ~60 seconds for boot, then install the Ubuntu NVIDIA driver + `uv` on the VM:

```bash
gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
  sudo apt-get update &&
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y ubuntu-drivers-common git curl &&
  sudo ubuntu-drivers install &&
  curl -LsSf https://astral.sh/uv/install.sh | sh &&
  sudo reboot
'
```

Wait ~60 seconds for the reboot, then verify the GPU and `git` SHA-256 support:

```bash
gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='nvidia-smi && git --version'
```

### 3. Copy the SHA-256 repository to the VM (no GitHub credentials on VM)

From `/Users/ryanmukai/Documents/github/ESR` on your Mac:

```bash
git bundle create /tmp/esr_in.bundle HEAD main
gcloud compute scp /tmp/esr_in.bundle "$GCP_VM":~/esr_in.bundle --zone="$GCP_ZONE"
rm /tmp/esr_in.bundle

gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
  git clone --branch main ~/esr_in.bundle ~/ESR &&
  cd ~/ESR &&
  git config user.name "CoderRyan800" &&
  git config user.email "rmukai68@gmail.com" &&
  ~/.local/bin/uv run --frozen pytest -v
'
```

### 4. Run Discovery -> Freeze Commit -> Held-Out Test

1. **Discovery (`smoke` + 90% clean behavioral gate + layers `0..26` sweep on 100 dev bundles) & freeze commit:**
   ```bash
   gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
     cd ~/ESR &&
     ~/.local/bin/uv run --frozen python esr001.py discover &&
     git add results/smoke.json results/dev_selected_layer_cases.jsonl results/freeze_manifest.json &&
     git commit -m "Freeze selected layer L* from dev discovery"
   '
   ```
   *(Optional off-VM mid-run backup before held-out testing: pull the freeze bundle back to your Mac and `git push origin main` right away.)*

2. **Frozen one-shot held-out test (`400` bundles at `L*`) & commit:**
   ```bash
   gcloud compute ssh "$GCP_VM" --zone="$GCP_ZONE" --command='
     cd ~/ESR &&
     ~/.local/bin/uv run --frozen python esr001.py test &&
     git add results/heldout_cases.jsonl results/heldout_summary.json &&
     git commit -m "Record held-out ESR-001 v1.2 evaluation results" &&
     git bundle create ~/esr_out.bundle HEAD main
   '
   ```

3. **Pull commits back to your Mac and push to GitHub:**
   ```bash
   gcloud compute scp "$GCP_VM":~/esr_out.bundle /tmp/esr_out.bundle --zone="$GCP_ZONE"
   git pull --ff-only /tmp/esr_out.bundle main
   rm /tmp/esr_out.bundle
   git push origin main
   ```

### 5. Tear down the GCP VM immediately (stop billing)

Once `git push origin main` succeeds and `git log -n 3` on your Mac shows both the freeze commit and held-out results commit:

```bash
gcloud compute instances delete "$GCP_VM" --zone="$GCP_ZONE" --quiet
gcloud compute instances list   # confirm 0 running instances
```
