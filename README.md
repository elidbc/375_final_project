# 375 Final Project — NSD Neural Encoding with ED-DPM

Neural encoding study on the [Natural Scenes Dataset (NSD)](https://doi.org/10.1038/s41593-021-00962-x) using the **ED-DPM** 256×256 classifier as a feature extractor, with an AlexNet baseline.

---

## Repository layout

```
375_final_project/
├── README.md                 # This file
├── requirements.txt          # Python dependencies (PyTorch, NSD analysis, etc.)
├── .gitignore
│
├── ED-DPM/                    # ED-DPM diffusion model (in-repo, no separate remote)
│   ├── entropy_driven_guided_diffusion/   # Core diffusion + classifier code
│   ├── scripts/              # Training & sampling (classifier_train, classifier_sample, etc.)
│   ├── setup.py
│   ├── README.md
│   ├── model_card.md
│   └── evaluations/          # Evaluation scripts (optional; not required for NSD study)
│
└── eddpm_nsd/                # NSD study code
    ├── nsd-eddpm.py          # ED-DPM classifier features → neural fitting (main study)
    ├── nsd_alexnet.py        # AlexNet baseline (same pipeline, different backbone)
    ├── hw2requirements.txt   # Extra deps for homework/assignment environment
    └── checkpoints/          # Model weights (not in git; *.pt ignored)
        ├── 256x256-classifier.pt
        └── 256x256_classifier+0.1ECT.pt
```

- **Root**: Project-wide config and docs.
- **ED-DPM**: Source for the classifier and diffusion utilities; `nsd-eddpm.py` adds `ED-DPM` to `sys.path` and imports from `entropy_driven_guided_diffusion`.
- **eddpm_nsd**: All NSD analysis scripts, checkpoints (local only), and study-specific requirements.

---

## Setup

1. **Clone and enter the repo**
   ```bash
   cd 375_final_project
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -e ED-DPM/
   ```

3. **Checkpoints (ED-DPM classifier)**  
   Place the ED-DPM classifier weights in `eddpm_nsd/checkpoints/`:
   - `256x256-classifier.pt`
   - `256x256_classifier+0.1ECT.pt`  
   These are not in the repo (see `.gitignore`). Obtain them as per the ED-DPM instructions or your course materials.

4. **NSD data**  
   The scripts use **gdown** to fetch NSD subset data from Google Drive when you run the study. No manual download is required if you have network access.

---

## Running the NSD study

### ED-DPM pipeline (`nsd-eddpm.py`)

This script compares three conditions: **random** (untrained classifier), **eddpm** (pretrained 256×256 classifier), and **eddpm_ect** (classifier + ECT). It extracts features from the ED-DPM classifier, fits Ridge regression to predict fMRI, and reports R² over noise ceiling.

**Smoke test (no NSD run, quick check):**
```bash
cd eddpm_nsd
python nsd-eddpm.py
```
Uses the default ECT checkpoint and device to load the model and run a short check.

**Full NSD study:**
```bash
cd eddpm_nsd
python nsd-eddpm.py --run-nsd
```

**Useful flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--run-nsd` | — | Run the full NSD pipeline; without it, only the smoke test runs. |
| `--device` | `cuda` | Device for model and tensors (`cuda` or `cpu`). |
| `--subj` | `subj01` | NSD subject: `subj01`, `subj02`, `subj05`, `subj07`. |
| `--batch-size` | `8` | Batch size for feature extraction (e.g. `4` or `2` if OOM on 16GB GPU). |
| `--pool-spatial-to` | `8` | Spatial pooling size for feature maps. |
| `--output-dir` | `outputs_eddpm` | Directory for outputs (e.g. results, plots). |
| `--checkpoint` | `…/checkpoints/256x256_classifier+0.1ECT.pt` | Checkpoint used for the **smoke test** only. |

**Examples:**
```bash
# Full study on GPU, default subject (subj01)
python nsd-eddpm.py --run-nsd --device cuda

# Different subject, smaller batch to avoid OOM
python nsd-eddpm.py --run-nsd --subj subj02 --batch-size 4

# CPU only
python nsd-eddpm.py --run-nsd --device cpu

# Custom output directory
python nsd-eddpm.py --run-nsd --output-dir my_results
```

Run from the **repo root** by pointing Python at the module and keeping `ED-DPM` on the path:
```bash
python eddpm_nsd/nsd-eddpm.py --run-nsd
```

---

### AlexNet baseline (`nsd_alexnet.py`)

AlexNet-based neural encoding using the same NSD pipeline (Ridge fit, R² over noise ceiling). No CLI flags; edit paths inside the script if needed.

**Requirements:**  
Precomputed checkpoints in the paths used in the script, e.g.:
- `out_imagenet/imagenet_model.pt`
- `out_barcode/barcode_model.pt`

**Run:**
```bash
cd eddpm_nsd
python nsd_alexnet.py
```

It evaluates **random**, **imagenet**, and **barcode** AlexNet models and writes heatmaps (e.g. `heatmap_*.png`) in the current directory.

---

## Summary

| Script | Purpose | CLI |
|--------|---------|-----|
| `eddpm_nsd/nsd-eddpm.py` | ED-DPM classifier → NSD neural encoding | Yes (`--run-nsd`, `--device`, `--subj`, etc.) |
| `eddpm_nsd/nsd_alexnet.py` | AlexNet baseline for NSD | No; run as-is, adjust paths in script if needed |

For the main NSD study with the ED-DPM classifier, use `nsd-eddpm.py --run-nsd` and the flags above.
