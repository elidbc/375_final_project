# BBScore Setup on VM + ED-DPM Integration

## 0. No conda? Disk space tight? Nested repo?

- **No conda:** Use the **venv (pip-only)** install below. BBScore runs fine with a plain Python venv.
- **Limited disk:** The 50GB figure is for *full* NSD/LeBel downloads. You can start with much less: set `SCIKIT_LEARN_DATA` to a small dir and run tier 1–2 validation only; NSD benchmarks will download data on first run (you can use a smaller benchmark or skip tier 3). See the **Disk space** section below.
- **Repo inside repo:** Having `bbscore_public/` inside `375_final_project/` is fine. Your `.gitignore` already has `bbscore_public/`, so the inner repo won’t be committed to the outer one. To contribute to BBScore, work inside `bbscore_public/` (its own `git remote`); your final project repo stays independent. Optionally clone BBScore as a **sibling** (e.g. `~/bbscore_public`) if you prefer to keep only your code in `375_final_project/`.

---

## 1. Getting BBScore onto this VM

### Option A: Clone inside your project (good for integration)

```bash
cd /home/ubuntu/375_final_project
git clone https://github.com/neuroailab/bbscore_public.git
cd bbscore_public
```

**Install script** (uses conda if present; skip if you don’t have conda and use Option A2 instead):

```bash
chmod +x install.sh
./install.sh --quick              # or --quick --cpu-only
```

### Option A2: Install **without conda** (venv + pip)

Use this if the VM has no conda. You only need Python 3.9+ and enough disk for the venv + PyTorch (~2–5 GB) and any data you actually use.

```bash
cd /home/ubuntu/375_final_project
git clone https://github.com/neuroailab/bbscore_public.git
cd bbscore_public

# Create venv (use python3.10 or python3.11 if available)
python3 -m venv .venv
source .venv/bin/activate   # Linux/macOS

# PyTorch first (pick one; adjust for your CUDA if needed)
pip install torch torchvision torchaudio   # GPU
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu   # CPU-only

# decord: from PyPI (may need build deps) or skip if you only use image benchmarks
pip install decord   # or: pip install decord  (if it fails, try conda later or skip video benchmarks)

# Rest of BBScore deps
pip install -r requirements.txt
```

If `decord` fails to install (common without conda), you can still run **image** benchmarks (e.g. NSD, ED-DPM); video benchmarks that need decord will fail until decord is installed.

### Data directory and disk space

BBScore uses `SCIKIT_LEARN_DATA` for cache and dataset downloads. You **must** set it; size depends on what you run.

- **Minimal (no big downloads):** use a small dir and only run tier 1–2 validation and/or ED-DPM + NSD once you’ve added the wrapper. Some benchmarks will download on first use.
  ```bash
  export SCIKIT_LEARN_DATA="/home/ubuntu/375_final_project/bbscore_data"
  mkdir -p "$SCIKIT_LEARN_DATA"
  echo 'export SCIKIT_LEARN_DATA="/home/ubuntu/375_final_project/bbscore_data"' >> ~/.bashrc
  source ~/.bashrc
  ```
- **Full NSD/LeBel (50GB+):** only needed if you run full validation (tier 3) or all NSD/LeBel benchmarks. If disk is tight, skip `validate.py --tier 3` and use a single benchmark (e.g. NSDV1Shared) with limited data.
- **Data on another drive:** set `SCIKIT_LEARN_DATA` to a path on the larger drive (e.g. `/mnt/data/bbscore_data`).

### After install (conda or venv)

- Activate the env: `conda activate bbscore` or `source .venv/bin/activate`.
- Set `SCIKIT_LEARN_DATA` as above (even if small).
- Validate what you can:
  ```bash
  python check_system.py --quick
  python validate.py --tier 1    # env + deps only
  python validate.py --tier 2    # model load/inference (no big data)
  # python validate.py --tier 3  # optional: downloads NSD/LeBel if you have space
  ```

### Option B: Clone as sibling (no nested repo)

If you prefer not to have BBScore inside your project tree:

```bash
cd /home/ubuntu   # or wherever you want
git clone https://github.com/neuroailab/bbscore_public.git
cd bbscore_public
# then same venv/conda install as above
```

Run BBScore from that directory and set `EDDPM_ROOT` (and `PYTHONPATH` if needed) so the ED-DPM wrapper can find your `375_final_project/ED-DPM` and checkpoints.

When using a **sibling** clone, set env so the ED-DPM wrapper finds your code and checkpoints:

```bash
export EDDPM_ROOT="/home/ubuntu/375_final_project/ED-DPM"
export EDDPM_CHECKPOINT_DIR="/home/ubuntu/375_final_project/eddpm_nsd/checkpoints"
```

---

## 2. Integrating the ED-DPM model into BBScore

BBScore expects each model to be a **wrapper class** that:

1. Implements **`get_model(identifier)`** → returns a single PyTorch `nn.Module` used for feature extraction.
2. Implements **`preprocess_fn(input_data, fps=None)`** → turns images (paths, arrays, PIL) into the tensor format your model expects.
3. Implements **`postprocess_fn(features_np)`** → flattens/reshapes captured features to `(batch, time, features)` for the metrics.

BBScore’s **FeatureExtractor** captures features by **registering forward hooks on named submodules** of the model returned by `get_model()`. So the module you return must have **child modules whose names are exactly the layer names** you pass to `run.py` (e.g. `down_64x64_end`, `middle_8x8`, `logits`). Your current ED-DPM code returns a **dict** of tensors from `forward()`; to work with BBScore we wrap it in a module that:

- Runs your ED-DPM classifier once in `forward(x)`.
- Passes each dict entry through a **named** `nn.Identity()` child so that the extractor’s hooks see the correct tensors.

Suggested layout:

1. **Add the ED-DPM model to BBScore’s registry**
   - In the BBScore repo: create `models/eddpm/` and add the wrapper and registration as in the skeleton below.
   - In `models/__init__.py`, add `"eddpm"` to the `MODEL_MODULES` list.

2. **Point the wrapper at your ED-DPM code**
   - Either copy the ED-DPM package (e.g. `ED-DPM/entropy_driven_guided_diffusion`) into the BBScore repo, or set `PYTHONPATH` so that `from entropy_driven_guided_diffusion.script_util import create_classifier, classifier_defaults` and `from entropy_driven_guided_diffusion.nn import timestep_embedding` resolve to your existing `375_final_project/ED-DPM` tree.

3. **Checkpoints**
   - The wrapper can load checkpoints from paths you specify (e.g. under `375_final_project/eddpm_nsd/checkpoints/`). Ensure those paths are available from the process that runs BBScore (same machine or mounted drive).

After that you can run:

```bash
python run.py --model eddpm_256_ect --layer down_64x64_end middle_8x8 logits --benchmark NSDV1Shared --metric ridge
```

(Adjust `--layer` to the layer names your wrapper exposes.)

---

## 3. ED-DPM layer names for `--layer`

Use the same keys your current code uses. For example:

- `first_conv_256x256`
- `down_64x64_end`
- `down_32x32_end`
- `down_16x16_end`
- `down_8x8_end`
- `middle_8x8`
- `logits`

You can pass one or more to `--layer` (e.g. `--layer down_64x64_end logits`).

---

## 4. Summary checklist

- [ ] Clone `bbscore_public` (inside `375_final_project` or as sibling; if inside, keep it in `.gitignore`).
- [ ] Install with **venv** (no conda): `python3 -m venv .venv`, `source .venv/bin/activate`, then PyTorch + `pip install -r requirements.txt` (and `decord` if possible).
- [ ] Set `SCIKIT_LEARN_DATA` to a writable path (can be small; increase or use another disk if you run full tier 3 / big benchmarks).
- [ ] Add `models/eddpm/` with the wrapper and register `eddpm_256` / `eddpm_256_ect` / `eddpm_random` in `MODEL_REGISTRY`.
- [ ] Add `"eddpm"` to `MODEL_MODULES` in `models/__init__.py`.
- [ ] Set `EDDPM_ROOT` and `EDDPM_CHECKPOINT_DIR` so the wrapper finds ED-DPM and checkpoints.
- [ ] Run `python check_system.py --quick` and `python validate.py --tier 1` (and tier 2; skip tier 3 if disk is limited).
- [ ] Run a test: `python run.py --model eddpm_256_ect --layer middle_8x8 --benchmark NSDV1Shared --metric ridge`.

**Files to add under BBScore:**

- `models/eddpm/eddpm.py` — copy from `eddpm_nsd/bbscore_eddpm_wrapper.py` (rename to `eddpm.py`).
- `models/eddpm/__init__.py` — copy from `eddpm_nsd/bbscore_eddpm_registry.py` and fix the import to `from .eddpm import EDDPMWrapper`.
- In `models/__init__.py`, add `"eddpm"` to the `MODEL_MODULES` list.
