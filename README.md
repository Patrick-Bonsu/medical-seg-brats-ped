# Pediatric Brain Tumor Segmentation
### 3D U-Net · BraTS 2023 PED · PyTorch · Apple Silicon (MPS)

A complete medical image segmentation pipeline built from scratch —
data loading, preprocessing, model architecture, training, evaluation,
and an interactive demo. Every architectural and design decision is
documented with the reasoning behind it.

---

## Results

| Region | Dice Score |
|---|---|
| Whole Tumor | 0.869 |
| Tumor Core | 0.414 * |
| Enhancing Tumor | 0.512 |

\* TC score is bimodal — patients with TC present score 0.75–0.85.
The low mean is driven by patients where TC is genuinely absent
(a known characteristic of pediatric brain tumors).

---

## Dataset

**BraTS 2023 Pediatric (PED) Challenge**
- 99 patients total — 79 train / 20 validation
- 4 MRI modalities per patient: T1n, T1c, T2, FLAIR
- 3 tumor sub-regions: SNFH, NETC, Enhancing Tumor
- Severe class imbalance: ~99.8% background voxels
- Available at: https://www.synapse.org/Synapse:syn51514105

---

## Architecture

3D U-Net with 4 encoder levels, bottleneck, and symmetric decoder.

Input:      (4, 128, 128, 128)  — 4 MRI channels, 128³ patch
Encoder:    32 → 64 → 128 → 256 channels (MaxPool between levels)
Bottleneck: 512 channels at 8³ spatial resolution
Decoder:    256 → 128 → 64 → 32 (ConvTranspose + skip connections)
Output:     (3, 128, 128, 128)  — 3 binary segmentation maps
Parameters: 10.8M trainable

**Key design decisions:**
- 3D convolutions capture volumetric context across all 3 spatial axes
- Skip connections preserve spatial detail lost during downsampling
- Output uses sigmoid not softmax — regions overlap by design
- bias=False in conv layers paired with BatchNorm (redundant otherwise)

---

## Training
Optimizer:    AdamW (lr=1e-4, weight_decay=1e-5)
Scheduler:    CosineAnnealingLR (T_max=50, eta_min=1e-6)
Loss:         BCE + Dice combined (0.5 / 0.5 weighting)
Batch size:   1 (3D volumes are memory intensive)
Epochs:       50 with early stopping (patience=10)
Hardware:     MacBook Pro M-series, MPS backend, 24GB unified memory
Training time: ~4 hours

**Why BCE + Dice:**
CrossEntropyLoss is dominated by the 99.8% background class.
A model predicting background everywhere achieves 99.8% accuracy
but zero medical usefulness. Dice loss directly optimises the
overlap metric and is immune to class imbalance. BCE sharpens
boundary predictions. Together they handle both problems.

---

## Preprocessing

- **Patch extraction:** 128³ patches from 240×240×155 volumes
- **Tumor-centered sampling:** 80% of patches centered on tumor voxels
- **Z-score normalization:** per modality, computed over non-zero brain voxels only
- **Augmentation:** random flip, 90° rotation, elastic deformation,
  intensity scale ±10%, intensity shift ±0.1

---

## Key findings

**What the model learned well:**
Whole tumor segmentation is consistent and reliable (Dice 0.87).
The model correctly identifies the full extent of tumor including
surrounding edema across nearly all validation patients.

**Where it struggles and why:**
Tumor core predictions are bimodal — excellent when TC exists,
near-zero when it does not. Many pediatric tumors have no organized
necrotic core, which differs from adult gliomas. The model
developed a habit of predicting TC inside any large tumor mass
because that was true for most training patients.

**The hollow prediction failure mode:**
On one worst-case patient, the model predicted a ring shape
where the ground truth was a solid filled mass. The model
learned that tumor centers are often a different region (TC/ET)
and incorrectly applied that prior to a patient whose center
was solid whole tumor.

---

## Project structure
medical_seg/
├── src/
│   ├── dataset.py      # BraTSDataset — lazy loading, patch sampling
│   ├── transforms.py   # Augmentation pipeline
│   ├── model.py        # 3D U-Net architecture
│   ├── losses.py       # DiceLoss, BCEDiceLoss, ChannelwiseDiceLoss
│   └── metrics.py
├── notebooks/
│   ├── 01_explore_data.ipynb       # Data exploration and visualisation
│   └── 03_evaluate.ipynb           # Evaluation and error analysis
├── checkpoints/
│   └── best_model.pth
├── results/
│   ├── training_curves.png
│   ├── dice_distribution.png
│   └── training_history_*.json
├── train.py            # Full training loop
├── app.py              # Gradio demo
└── config.yaml

---

## Model weights

The checkpoint (`best_model.pth`, ~124MB) exceeds GitHub's file size limit and is not
included in this repository. Two options to get it:

**Option 1 — Train from scratch (~4 hours on Apple M-series MPS):**
```bash
# Place BraTS 2023 PED data at data/brats2023/<patient_id>/
# Dataset: https://www.synapse.org/Synapse:syn51514105
python train.py
```

**Option 2 — Download model weights**

Weights are hosted on HuggingFace (too large for GitHub):

```bash
pip install huggingface_hub

python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='Patrick-Bonsu/brats-ped-unet',
    filename='best_model.pth',
    local_dir='checkpoints/'
)
"
```

---

## Running the demo

```bash
# Install dependencies
pip install -r requirements.txt

# Run the demo
python app.py

# Open in browser
http://localhost:7860
```

Upload all 4 NIfTI modalities for one patient to see predictions.

---

## Limitations

- Trained on 99 patients — limited generalisation to unseen scanners
- Center patch inference only — sliding window would be more thorough
- Not validated for clinical use — research prototype only
- TC predictions unreliable for patients without organised tumor core

---

## What I would do differently with more data

1. Sliding window inference across the full volume
2. Per-class loss weighting — penalise false positive TC more heavily
3. Increase base_channels to 48 for more model capacity
4. Two-stage pipeline — detect TC presence first, then segment
5. Test time augmentation — average predictions across flipped volumes