"""
ED-DPM Classifier Feature Extractor + NSD Neural Fitting Study
(timestep-grid variant)

Replicates the NSD neural-encoding analysis from nsd_alexnet.py using the
ED-DPM 256x256 classifier (EncoderUNetModel) instead of AlexNet.

Extends the single-timestep (t=0) baseline to a configurable grid of
diffusion timesteps.  For each timestep t, clean images x_0 are forward-
noised to x_t via the ED-DPM repo's diffusion object (q_sample), and the
classifier features are extracted from x_t conditioned on t.

Three model conditions are compared:
    1. random   – randomly-initialised ED-DPM classifier
    2. eddpm    – pretrained 256x256 classifier  (256x256-classifier.pt)
    3. eddpm_ect – pretrained 256x256 classifier + ECT (256x256_classifier+0.1ECT.pt)

Usage:
    python nsd-eddpm-tgrid.py                        # smoke test only
    python nsd-eddpm-tgrid.py --run-nsd              # full NSD study (t=0 only)
    python nsd-eddpm-tgrid.py --run-nsd --t-grid "0,50,100,200,400,700,999"
"""

# ================================================================
# 1. IMPORTS
# ================================================================
import sys
import os
from os.path import exists

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as transforms

from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score as r2_score_sklearn

import gdown

# ================================================================
# 2. ED-DPM PATH SETUP & CLASSIFIER IMPORTS
# ================================================================
_EDDPM_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ED-DPM")
)
if _EDDPM_ROOT not in sys.path:
    sys.path.insert(0, _EDDPM_ROOT)

from entropy_driven_guided_diffusion.script_util import (
    create_classifier,
    classifier_defaults,
    create_gaussian_diffusion,
)
from entropy_driven_guided_diffusion.nn import timestep_embedding

# ================================================================
# 3. CONSTANTS
# ================================================================
NCSNR_THRESHOLD = 0.2

REQUIRED_KEYS = [
    "down_64x64_end",
    "down_32x32_end",
    "down_16x16_end",
    "down_8x8_end",
    "middle_8x8",
    "logits",
]

_TARGET_RESOLUTIONS = {64, 32, 16, 8}
_KEY_FOR_RES = {
    64: "down_64x64_end",
    32: "down_32x32_end",
    16: "down_16x16_end",
    8:  "down_8x8_end",
}

NSD_FILE_IDS = {
    "subj01": "13cRiwhjurCdr4G2omRZSOMO_tmatjdQr",
    "subj02": "1MO9reLoV4fqu6Weh4gmE78KJVtxg72ID",
    "subj05": "11dPt3Llj6eAEDJnaRy8Ch5CxfeKijX_t",
    "subj07": "1HX-6t4c6js6J_vP4Xo0h1fbK2WINpwem",
}

# ED-DPM classifier was trained on images centre-cropped & scaled to [-1, 1].
EDDPM_PREPROCESS = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(256),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

RIDGE_ALPHAS = [
    1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
    0.1, 1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7,
]

DESIRED_AREAS_ORDER = ["V1", "V2", "V3", "V4", "ventral", "parietal", "lateral"]


# ================================================================
# 4. ED-DPM CLASSIFIER FEATURE WRAPPER
# ================================================================
class EDDPMClassifierFeatures(nn.Module):
    """
    Thin wrapper around the ED-DPM 256x256 classifier that returns a
    dictionary of intermediate feature maps at key encoder-stage boundaries.

    Returned keys and expected shapes (B = batch size):
        down_64x64_end     : [B, C,   64,  64]
        down_32x32_end     : [B, C,   32,  32]
        down_16x16_end     : [B, C,   16,  16]
        down_8x8_end       : [B, C,    8,   8]
        middle_8x8         : [B, C,    8,   8]
        logits             : [B, 1000]
    """

    def __init__(
        self,
        checkpoint_path: str | None = None,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self._device = torch.device(device)

        defaults = classifier_defaults()
        defaults["image_size"] = 256
        self.classifier: nn.Module = create_classifier(**defaults)
        print(f"Classifier")

        if checkpoint_path is not None:
            state_dict = torch.load(
                checkpoint_path,
                map_location=self._device,
                weights_only=False,
            )
            self.classifier.load_state_dict(state_dict)

        self.classifier.to(self._device)
        self.classifier.eval()

        for p in self.classifier.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if timesteps is None:
            timesteps = torch.zeros(x.shape[0], device=x.device, dtype=torch.long)

        emb = self.classifier.time_embed(
            timestep_embedding(timesteps, self.classifier.model_channels)
        )

        cast_dtype = self.classifier.dtype
        features: dict[str, torch.Tensor] = {}
        h = x.type(cast_dtype)

        # Walk through encoder blocks, capturing the *last* output at each
        # target spatial resolution.
        last_at_res: dict[int, torch.Tensor] = {}

        for idx, module in enumerate(self.classifier.input_blocks):
            h = module(h, emb)
            spatial = h.shape[-1]

            if spatial in _TARGET_RESOLUTIONS:
                last_at_res[spatial] = h.type(x.dtype)

        for res, key in _KEY_FOR_RES.items():
            assert res in last_at_res, (
                f"Resolution {res} never seen — saw {sorted(last_at_res.keys())}"
            )
            features[key] = last_at_res[res]

        h = self.classifier.middle_block(h, emb)
        features["middle_8x8"] = h.type(x.dtype)

        logits = self.classifier.out(h.type(x.dtype))
        features["logits"] = logits

        return features


# ================================================================
# 4b. DIFFUSION OBJECT (for forward noising via q_sample)
# ================================================================
def make_diffusion(steps: int = 1000, noise_schedule: str = "linear"):
    """Instantiate the ED-DPM / guided-diffusion SpacedDiffusion object once."""
    return create_gaussian_diffusion(
        steps=steps,
        noise_schedule=noise_schedule,
    )


# ================================================================
# 5. NSD HELPER FUNCTIONS
# ================================================================
def r2_over_nc(y, y_pred, ncsnr=None):
    """
    R^2 normalised by the noise ceiling (Finzi et al. 2022).
    NC = ncsnr^2 / (ncsnr^2 + 1/num_trials)   with num_trials = 3.
    """
    r2 = r2_score_sklearn(y, y_pred, multioutput="raw_values")
    if ncsnr is None:
        return r2
    NC = (ncsnr ** 2) / ((ncsnr ** 2) + (1.0 / 3.0))
    return r2 / NC


def get_metadata_concat_hemi(Y):
    """Concatenate L/R hemisphere metadata for nsdgeneral voxels."""
    ncsnr_full = np.concatenate((
        Y["voxel_metadata"]["lh"]["lh.ncsnr"],
        Y["voxel_metadata"]["rh"]["rh.ncsnr"],
    ))
    nsdgeneral_idx = np.concatenate((
        Y["voxel_metadata"]["lh"]["lh.nsdgeneral.label"],
        Y["voxel_metadata"]["rh"]["rh.nsdgeneral.label"],
    ))
    nsdgeneral_mask = np.logical_and(nsdgeneral_idx == "nsdgeneral", ncsnr_full > 0)
    ncsnr_nsdgeneral = ncsnr_full[nsdgeneral_mask]

    metadata_lh = pd.DataFrame(Y["voxel_metadata"]["lh"])
    metadata_rh = pd.DataFrame(Y["voxel_metadata"]["rh"])
    nsdgeneral_metadata_df = pd.concat([metadata_lh, metadata_rh])[nsdgeneral_mask]

    return ncsnr_nsdgeneral, nsdgeneral_metadata_df


def get_data_dict(Y, brain_data_rep_averaged, ncsnr_nsdgeneral,
                  nsdgeneral_metadata_df, verbose=True):
    """
    Select voxels with reliable responses (ncsnr > threshold) for each
    brain area and return a dict of responses + ncsnr arrays.
    """
    data_dict = {}

    for area in ["ventral", "parietal", "lateral"]:
        data_dict[area] = {}
        lh = nsdgeneral_metadata_df["lh.streams.label"].astype(str).str.contains(area, na=False)
        rh = nsdgeneral_metadata_df["rh.streams.label"].astype(str).str.contains(area, na=False)
        mask = np.logical_and(np.logical_or(lh, rh),
                              ncsnr_nsdgeneral > NCSNR_THRESHOLD)
        if verbose:
            print(f"  {area:>8s}: {np.sum(mask)} voxels")
        data_dict[area]["responses"] = brain_data_rep_averaged[:, mask].copy()
        data_dict[area]["ncsnr"] = ncsnr_nsdgeneral[mask].copy()

    for area in ["V1", "V2", "V3", "V4"]:
        data_dict[area] = {}
        lh = nsdgeneral_metadata_df["lh.prf-visualrois.label"].astype(str).str.contains(area, na=False)
        rh = nsdgeneral_metadata_df["rh.prf-visualrois.label"].astype(str).str.contains(area, na=False)
        mask = np.logical_and(np.logical_or(lh, rh),
                              ncsnr_nsdgeneral > NCSNR_THRESHOLD)
        if verbose:
            print(f"  {area:>8s}: {np.sum(mask)} voxels")
        data_dict[area]["responses"] = brain_data_rep_averaged[:, mask].copy()
        data_dict[area]["ncsnr"] = ncsnr_nsdgeneral[mask].copy()

    return data_dict


# ================================================================
# 6. FEATURE EXTRACTION
# ================================================================
def get_model_activations(
    model,
    image_data,
    preprocess_fn,
    device,
    batch_size=32,
    pool_spatial_to=8,
    timestep=0,
    diffusion=None,
    noise_seed=0,
):
    """
    Extract features from *model* for every image in *image_data* (numpy
    uint8 array [N, H, W, 3]).

    When *timestep* > 0, the preprocessed clean image x_0 is forward-noised
    to x_t via ``diffusion.q_sample(...)`` before being fed to the model.
    Noise is drawn deterministically from a ``torch.Generator`` seeded with
    *noise_seed* so that results are reproducible across runs.

    Spatial feature maps larger than *pool_spatial_to* are adaptively
    average-pooled before flattening so that ridge regression stays
    tractable (e.g. 64x64 × C → 8x8 × C).
    """
    pool = nn.AdaptiveAvgPool2d((pool_spatial_to, pool_spatial_to))
    model.eval()
    all_features: dict[str, list[np.ndarray]] = {}
    n = len(image_data)

    # Deterministic noise generator (re-created per call so that train/test
    # each get their own reproducible stream).
    rng = torch.Generator(device=device).manual_seed(noise_seed)

    for i in range(0, n, batch_size):
        batch_imgs = image_data[i : i + batch_size]
        x0 = torch.stack(
            [preprocess_fn(Image.fromarray(img)) for img in batch_imgs]
        ).to(device)

        bs_actual = x0.shape[0]
        t_tensor = torch.full(
            (bs_actual,), timestep, device=device, dtype=torch.long
        )

        # Forward-noise x_0 → x_t when t > 0.
        if timestep > 0 and diffusion is not None:
            noise = torch.randn(x0.shape, generator=rng, device=device)
            x_t = diffusion.q_sample(x_start=x0, t=t_tensor, noise=noise)
        else:
            x_t = x0

        with torch.no_grad():
            out = model(x_t, timesteps=t_tensor)

        for key, feat in out.items():
            if feat.ndim == 4 and feat.shape[-1] > pool_spatial_to:
                feat = pool(feat)
            feat = feat.flatten(start_dim=1)  # [B, D]

            if key not in all_features:
                all_features[key] = []
            all_features[key].append(feat.cpu().numpy())

        del x0, x_t, out
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {key: np.concatenate(val, axis=0) for key, val in all_features.items()}


# ================================================================
# 7. NSD DATA LOADING
# ================================================================
def download_nsd_data(subj: str, datadir: str):
    """Download (if needed) and load the NSD pickle for *subj*."""
    os.makedirs(datadir, exist_ok=True)
    file_id = NSD_FILE_IDS[subj]
    url = f"https://drive.google.com/uc?id={file_id}&export=download"
    output = os.path.join(datadir, f"{subj}_nativesurface_nsdgeneral.pkl")
    if not exists(output):
        gdown.download(url, output, quiet=False)
    Y = np.load(output, allow_pickle=True)
    print(f"Loaded NSD data for {subj}  —  keys: {list(Y.keys())}")
    for partition in ["train", "val", "test"]:
        print(f"  image_data[{partition}]: {Y['image_data'][partition].shape}")
    return Y


def prepare_fmri_data(Y):
    """
    From the NSD pickle, build train/test fMRI dictionaries keyed by brain
    area, as well as the train/test image arrays.
    """
    ncsnr_nsdgeneral, nsdgeneral_metadata_df = get_metadata_concat_hemi(Y)

    # Concatenate train+val brain data and average over repetitions.
    train_brain = np.concatenate((
        Y["brain_data"]["train"]["lh"],
        Y["brain_data"]["train"]["rh"],
    ), axis=2)
    val_brain = np.concatenate((
        Y["brain_data"]["val"]["lh"],
        Y["brain_data"]["val"]["rh"],
    ), axis=2)
    train_brain = np.mean(np.concatenate((train_brain, val_brain), axis=0), axis=1)

    test_brain = np.concatenate((
        Y["brain_data"]["test"]["lh"],
        Y["brain_data"]["test"]["rh"],
    ), axis=2)
    test_brain = np.mean(test_brain, axis=1)

    print("Building fMRI data dicts …")
    train_fmri = get_data_dict(Y, train_brain, ncsnr_nsdgeneral, nsdgeneral_metadata_df)
    test_fmri  = get_data_dict(Y, test_brain,  ncsnr_nsdgeneral, nsdgeneral_metadata_df)

    train_images = np.concatenate((Y["image_data"]["train"],
                                   Y["image_data"]["val"]), axis=0)
    test_images  = Y["image_data"]["test"]

    return train_fmri, test_fmri, train_images, test_images


# ================================================================
# 8. REGRESSION & PLOTTING
# ================================================================
def run_regression(features_train, features_test, train_fmri, test_fmri,
                   desired_layers, model_name):
    """
    Fit RidgeCV from each layer's features to every brain area and return
    a DataFrame of mean normalised-R^2 scores (rows = layers, cols = areas).
    """
    brain_areas = list(train_fmri.keys())
    scores: dict[str, dict[str, float]] = {layer: {} for layer in desired_layers}

    for layer in desired_layers:
        if layer not in features_train:
            print(f"  Warning: layer '{layer}' not in model outputs — skipping")
            continue

        X_train = features_train[layer]
        X_test  = features_test[layer]
        print(f"  {layer:25s}  train {X_train.shape}  test {X_test.shape}")

        for area in brain_areas:
            y_train = train_fmri[area]["responses"]
            y_test  = test_fmri[area]["responses"]
            test_ncsnr = test_fmri[area]["ncsnr"]

            if X_train.shape[0] != y_train.shape[0]:
                print(f"    sample mismatch for {area} — skipping")
                continue

            ridge = RidgeCV(alphas=RIDGE_ALPHAS)
            ridge.fit(X_train, y_train)
            y_pred = ridge.predict(X_test)

            r2_normed = r2_over_nc(y_test, y_pred, test_ncsnr)
            avg = float(np.mean(r2_normed))
            scores[layer][area] = avg
            print(f"    {area:>8s}  alpha={ridge.alpha_:<10.2g}  R2/NC={avg:.4f}")

        print("    " + "=" * 50)

    df = pd.DataFrame(scores).T
    df = df[[a for a in DESIRED_AREAS_ORDER if a in df.columns]]
    return df


def plot_heatmap(df, model_name, output_dir):
    """Save a layer × brain-area heatmap as PNG."""
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    sns.heatmap(df, annot=True, cmap="viridis", fmt=".3f")
    plt.title(f"R2 / Noise Ceiling  —  {model_name}")
    plt.xlabel("Brain Area")
    plt.ylabel("Layer")
    plt.tight_layout()
    path = os.path.join(output_dir, f"heatmap_{model_name}.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  Saved {path}")


# ================================================================
# 9. MAIN: FULL NSD STUDY
# ================================================================
def main(
    subj: str = "subj01",
    device: str = "cuda",
    batch_size: int = 8,
    pool_spatial_to: int = 8,
    output_dir: str = "outputs_eddpm",
    t_grid: list[int] | None = None,
):
    if t_grid is None:
        t_grid = [0]

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Timestep grid: {t_grid}\n")

    ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")

    # ── 1. Download & prepare NSD data ───────────────────────────────
    datadir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    Y = download_nsd_data(subj, datadir)

    # Plot an example NSD image.
    os.makedirs(output_dir, exist_ok=True)
    plt.imshow(Y["image_data"]["test"][10])
    plt.axis("off")
    plt.savefig(os.path.join(output_dir, "nsd_example.png"),
                bbox_inches="tight", dpi=300)
    plt.close()

    train_fmri, test_fmri, train_images, test_images = prepare_fmri_data(Y)
    del Y  # free memory

    # ── 1b. Create diffusion object once (needed for t > 0) ──────────
    needs_diffusion = any(t > 0 for t in t_grid)
    diffusion = make_diffusion() if needs_diffusion else None

    # ── 2. Model configs: (name, checkpoint_path or None for random) ──
    model_configs: list[tuple[str, str | None]] = [
        ("eddpm", os.path.join(ckpt_dir, "256x256-classifier.pt")),
        ("eddpm_ect", os.path.join(ckpt_dir, "256x256_classifier+0.1ECT.pt")),
    ]

    model_results: dict[str, pd.DataFrame] = {}

    for model_name, ckpt_path in model_configs:
        if ckpt_path is not None and not exists(ckpt_path):
            print(f"\nSkipping {model_name} — checkpoint not found: {ckpt_path}")
            continue

        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")

        print("Loading model …")
        model = EDDPMClassifierFeatures(
            checkpoint_path=ckpt_path,
            device=device,
        )

        for timestep in t_grid:
            run_tag = f"{model_name}_t{timestep:04d}"
            print(f"\n  ── timestep {timestep}  ({run_tag}) ──")

            print("  Extracting train features …")
            feat_train = get_model_activations(
                model, train_images, EDDPM_PREPROCESS, device,
                batch_size=batch_size,
                pool_spatial_to=pool_spatial_to,
                timestep=timestep,
                diffusion=diffusion,
                noise_seed=42,
            )
            print("  Extracting test features …")
            feat_test = get_model_activations(
                model, test_images, EDDPM_PREPROCESS, device,
                batch_size=batch_size,
                pool_spatial_to=pool_spatial_to,
                timestep=timestep,
                diffusion=diffusion,
                noise_seed=123,
            )

            print("  Ridge regression …")
            df_scores = run_regression(
                feat_train, feat_test, train_fmri, test_fmri,
                desired_layers=REQUIRED_KEYS, model_name=run_tag,
            )
            model_results[run_tag] = df_scores
            plot_heatmap(df_scores, run_tag, output_dir)

            del feat_train, feat_test

        # Free model and GPU cache after all timesteps for this model.
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── 3. Summary ───────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("All done.  Score tables:")
    print(f"{'='*60}")
    for name, df in model_results.items():
        print(f"\n{name}:")
        print(df.to_string())

    return model_results


# ================================================================
# 10. SMOKE TEST
# ================================================================
def smoke_test(checkpoint_path: str, device: str = "cpu") -> None:
    """Quick sanity check with a dummy batch (t=0 and t>0)."""
    print(f"Loading ED-DPM classifier from: {checkpoint_path}")
    model = EDDPMClassifierFeatures(checkpoint_path, device=device)
    print("Model loaded.\n")

    B = 2
    dummy = torch.randn(B, 3, 256, 256, device=device)

    # -- t = 0 (clean) --
    print("--- Forward pass (timesteps=None -> zeros) ---")
    out = model(dummy)

    print(f"\nReturned keys ({len(out)}):")
    for key, tensor in out.items():
        print(f"  {key:25s}  {list(tensor.shape)}")

    missing = set(REQUIRED_KEYS) - set(out.keys())
    extra   = set(out.keys()) - set(REQUIRED_KEYS)
    assert not missing, f"Missing keys: {missing}"
    assert not extra,   f"Unexpected extra keys: {extra}"
    print("\nAll required keys present, no extras.")

    for key, tensor in out.items():
        assert tensor.shape[0] == B, f"{key} batch dim {tensor.shape[0]} != {B}"
    print("Batch dimension correct for all tensors.")

    assert out["down_64x64_end"].shape[-1] == 64
    assert out["down_32x32_end"].shape[-1] == 32
    assert out["down_16x16_end"].shape[-1] == 16
    assert out["down_8x8_end"].shape[-1] == 8
    assert out["middle_8x8"].shape[-1] == 8
    assert out["logits"].shape == (B, 1000)
    print("All spatial dimensions and logits shape match expectations.")

    # -- t > 0 (explicit nonzero timestep) --
    print("\n--- Forward pass (timesteps=200) ---")
    t_200 = torch.full((B,), 200, device=device, dtype=torch.long)
    out2 = model(dummy, timesteps=t_200)
    assert set(out2.keys()) == set(REQUIRED_KEYS), "Key mismatch at t=200"
    for key, tensor in out2.items():
        assert tensor.shape[0] == B, f"{key} batch dim wrong at t=200"
    print("Nonzero-timestep forward pass OK.")

    # -- q_sample round-trip check --
    print("\n--- q_sample smoke check ---")
    diff = make_diffusion()
    t50 = torch.full((B,), 50, device=device, dtype=torch.long)
    x_t = diff.q_sample(x_start=dummy, t=t50)
    assert x_t.shape == dummy.shape, f"q_sample shape mismatch: {x_t.shape}"
    print("q_sample returned correct shape.")

    print("\nSmoke test passed.")


# ================================================================
# 11. CLI ENTRY POINT
# ================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="ED-DPM classifier feature-extractor & NSD study",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "checkpoints",
            "256x256_classifier+0.1ECT.pt",
        ),
        help="Checkpoint for the smoke test.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--subj", type=str, default="subj01",
                        choices=list(NSD_FILE_IDS.keys()))
    parser.add_argument("--batch-size", type=int, default=8,
                    help="Batch size for feature extraction (lower if OOM; try 4 or 2 on 16GB GPU)")
    parser.add_argument("--pool-spatial-to", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default="outputs_eddpm")
    parser.add_argument("--run-nsd", action="store_true",
                        help="Run the full NSD study instead of just the smoke test.")
    parser.add_argument(
        "--t-grid", type=str, default="0",
        help='Comma-separated diffusion timesteps, e.g. "0,50,100,200,400,700,999"',
    )
    args = parser.parse_args()

    t_grid = [int(x.strip()) for x in args.t_grid.split(",")]

    if args.run_nsd:
        main(
            subj=args.subj,
            device=args.device,
            batch_size=args.batch_size,
            pool_spatial_to=args.pool_spatial_to,
            output_dir=args.output_dir,
            t_grid=t_grid,
        )
    else:
        smoke_test(args.checkpoint, args.device)
