import sys
from pathlib import Path as _Path

_BASE_DIR = _Path(__file__).parent
sys.path.insert(0, str(_BASE_DIR / 'src'))

import numpy as np
import torch
import nibabel as nib
import gradio as gr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import tempfile
import os

from model import UNet3D


# ── Load model once at startup ────────────────────────────────────────────────
# WHY load at startup and not inside the prediction function:
# Loading a model takes 1-2 seconds. If we loaded it on every
# prediction call, the user would wait every time. Loading once
# at startup means the model sits in memory ready to predict instantly.

CHECKPOINT_PATH = str(_BASE_DIR / 'checkpoints' / 'best_model.pth')
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def load_model():
    model = UNet3D(in_channels=4, out_channels=3, base_channels=32)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Model loaded from epoch {checkpoint['epoch']}")
    return model

model = load_model()


# ── Preprocessing ─────────────────────────────────────────────────────────────

def normalize(volume):
    """
    Z-score normalization over non-zero brain voxels.
    Must match exactly what was done during training —
    any mismatch causes the model to see a different
    distribution than it was trained on → poor predictions.
    """
    normalized = np.zeros_like(volume, dtype=np.float32)
    for ch in range(volume.shape[0]):
        channel    = volume[ch]
        brain_mask = channel > 0
        if brain_mask.sum() == 0:
            continue
        mean = channel[brain_mask].mean()
        std  = channel[brain_mask].std()
        if std == 0:
            std = 1.0
        normalized[ch][brain_mask] = (channel[brain_mask] - mean) / std
    return normalized


def extract_center_patch(volume, patch_size=(128, 128, 128)):
    """Extract center patch from volume for inference."""
    _, H, W, D = volume.shape
    ph, pw, pd = patch_size
    x1 = (H - ph) // 2
    y1 = (W - pw) // 2
    z1 = (D - pd) // 2
    return volume[:, x1:x1+ph, y1:y1+pw, z1:z1+pd], (x1, y1, z1)


# ── Prediction ────────────────────────────────────────────────────────────────

def predict(t1n_path, t1c_path, t2w_path, t2f_path):
    """
    Load 4 uploaded MRI files, run inference, return overlay figure.
    This is the main function Gradio calls when the user clicks Submit.
    """

    # ── Validate inputs ───────────────────────────────────────────
    if any(p is None for p in [t1n_path, t1c_path, t2w_path, t2f_path]):
        return None, "Please upload all 4 MRI modalities before submitting."

    try:
        # ── Load volumes ──────────────────────────────────────────
        modality_paths = [t1n_path, t1c_path, t2w_path, t2f_path]
        volumes = []
        for path in modality_paths:
            vol = nib.load(path).get_fdata(dtype=np.float32)
            volumes.append(vol)

        # Stack to (4, H, W, D)
        image = np.stack(volumes, axis=0)
        original_shape = image.shape

        # ── Preprocess ────────────────────────────────────────────
        image = normalize(image)
        patch, (x1, y1, z1) = extract_center_patch(image)

        # ── Inference ─────────────────────────────────────────────
        tensor = torch.from_numpy(patch).float().unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.sigmoid(logits)
            pred   = (probs > 0.5).float()

        pred  = pred.squeeze(0).cpu().numpy()   # (3, 128, 128, 128)
        probs = probs.squeeze(0).cpu().numpy()

        # ── Find best slice to display ────────────────────────────
        # Show the slice with the most predicted tumor
        tumor_per_slice = pred[0].sum(axis=(0, 1))
        if tumor_per_slice.max() == 0:
            best_slice = pred.shape[3] // 2    # fallback to center
            tumor_found = False
        else:
            best_slice = int(tumor_per_slice.argmax())
            tumor_found = True

        # ── Build visualization ───────────────────────────────────
        fig = build_figure(
            patch, pred, probs,
            best_slice, tumor_found
        )

        # Build result summary
        wt_voxels = int(pred[0].sum())
        tc_voxels = int(pred[1].sum())
        et_voxels = int(pred[2].sum())

        if not tumor_found:
            summary = "No tumor detected above confidence threshold."
        else:
            summary = (
                f"Tumor detected at slice {best_slice + z1} "
                f"(patch slice {best_slice})\n\n"
                f"Predicted voxel counts:\n"
                f"  Whole tumor:     {wt_voxels:,} voxels\n"
                f"  Tumor core:      {tc_voxels:,} voxels\n"
                f"  Enhancing tumor: {et_voxels:,} voxels\n\n"
                f"Note: predictions are on the center 128³ patch.\n"
                f"Full volume inference would require sliding window."
            )

        return fig, summary

    except Exception as e:
        return None, f"Error during prediction: {str(e)}"


def build_figure(patch, pred, probs, slice_idx, tumor_found):
    """
    Build a matplotlib figure showing:
    Row 1: 4 MRI modalities at the best slice
    Row 2: 3 prediction overlays (one per tumor region)
    """
    modality_names = ['T1 native', 'T1 contrast', 'T2', 'FLAIR']
    region_names   = ['Whole Tumor', 'Tumor Core', 'Enhancing Tumor']
    region_colors  = [
        [0.2, 0.6, 1.0],   # blue  for WT
        [1.0, 0.5, 0.1],   # orange for TC
        [1.0, 0.2, 0.2],   # red   for ET
    ]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.patch.set_facecolor('#1a1a2e')

    for ax in axes.flat:
        ax.set_facecolor('#1a1a2e')
        ax.axis('off')

    # ── Row 1: MRI modalities ─────────────────────────────────────
    for col, (mod_name) in enumerate(modality_names):
        slc = patch[col, :, :, slice_idx].T
        axes[0, col].imshow(slc, cmap='gray', origin='lower')
        axes[0, col].set_title(mod_name, color='white', fontsize=12, pad=8)

    # ── Row 2: Segmentation overlays ──────────────────────────────
    for col, (region, color) in enumerate(zip(region_names, region_colors)):
        # Use T1 contrast as background — most informative for tumor
        background = patch[1, :, :, slice_idx].T

        # Normalize background to 0-1 for display
        bg_min, bg_max = background.min(), background.max()
        if bg_max > bg_min:
            background = (background - bg_min) / (bg_max - bg_min)

        # Create RGB image from grayscale background
        rgb = np.stack([background] * 3, axis=-1)

        # Overlay prediction mask with color
        mask_slice = pred[col, :, :, slice_idx].T
        for ch_idx, c in enumerate(color):
            rgb[:, :, ch_idx] = np.where(
                mask_slice > 0,
                c,
                rgb[:, :, ch_idx]
            )

        axes[1, col].imshow(rgb, origin='lower')
        axes[1, col].set_title(
            f'{region}\n(shown in color)',
            color='white', fontsize=11, pad=8
        )

    # ── Legend ────────────────────────────────────────────────────
    patches = [
        mpatches.Patch(color=[0.2, 0.6, 1.0], label='Whole Tumor'),
        mpatches.Patch(color=[1.0, 0.5, 0.1], label='Tumor Core'),
        mpatches.Patch(color=[1.0, 0.2, 0.2], label='Enhancing Tumor'),
    ]
    fig.legend(
        handles=patches,
        loc='lower center',
        ncol=3,
        fontsize=11,
        facecolor='#2a2a4e',
        labelcolor='white',
        framealpha=0.8,
        bbox_to_anchor=(0.5, 0.01)
    )

    status = "Tumor regions highlighted" if tumor_found else "No tumor detected"
    fig.suptitle(
        f'BraTS PED Tumor Segmentation — {status}\n'
        f'Displaying axial slice {slice_idx}',
        color='white', fontsize=13, y=0.98
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    return fig


# ── Gradio interface ──────────────────────────────────────────────────────────

def build_interface():
    with gr.Blocks(
        title="BraTS Pediatric Tumor Segmentation",
        theme=gr.themes.Soft()
    ) as demo:

        gr.Markdown("""
        # 🧠 Pediatric Brain Tumor Segmentation
        **3D U-Net trained on BraTS 2023 Pediatric dataset**

        Upload all 4 MRI modalities for one patient to see tumor segmentation predictions.
        The model segments three overlapping regions:
        - **Whole Tumor** — full extent including edema
        - **Tumor Core** — solid tumor mass
        - **Enhancing Tumor** — most aggressive cells (contrast-enhancing)

        ---
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Upload MRI Modalities")
                gr.Markdown("All four files must be in `.nii` or `.nii.gz` format")

                t1n = gr.File(label="T1 native (t1n.nii.gz)",   file_types=[".gz", ".nii"])
                t1c = gr.File(label="T1 contrast (t1c.nii.gz)", file_types=[".gz", ".nii"])
                t2w = gr.File(label="T2 weighted (t2w.nii.gz)", file_types=[".gz", ".nii"])
                t2f = gr.File(label="FLAIR (t2f.nii.gz)",       file_types=[".gz", ".nii"])

                submit_btn = gr.Button(
                    "Run Segmentation",
                    variant="primary",
                    size="lg"
                )

                gr.Markdown("""
                ---
                **Model details:**
                - Architecture: 3D U-Net (10.8M parameters)
                - Training data: 79 BraTS 2023 PED patients
                - Input: 128×128×128 center patch
                - Validation WT Dice: 0.869
                """)

            with gr.Column(scale=2):
                gr.Markdown("### Segmentation Results")
                output_plot = gr.Plot(label="MRI slices + segmentation overlay")
                output_text = gr.Textbox(
                    label="Prediction summary",
                    lines=8,
                    interactive=False
                )

        submit_btn.click(
            fn=predict,
            inputs=[t1n, t1c, t2w, t2f],
            outputs=[output_plot, output_text]
        )

        gr.Markdown("""
        ---
        **How to test:** Use any patient folder from the BraTS 2023 PED dataset.
        Upload the four `.nii.gz` files ending in `t1n`, `t1c`, `t2w`, and `t2f`.

        **Limitations:** This model was trained on 79 pediatric patients.
        It is a research prototype — not validated for clinical use.
        """)

    return demo


if __name__ == '__main__':
    demo = build_interface()
    demo.launch(
        share=False,        # set True to get a public URL
        server_port=7860,
        show_error=True,
    )