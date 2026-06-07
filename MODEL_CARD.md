# Model Card — BraTS PED 3D U-Net

## Model description
3D U-Net for pediatric brain tumor segmentation.
Segments three overlapping tumor regions from 4-channel MRI input.
Trained on the BraTS 2023 Pediatric challenge dataset.

## Intended use
- Research and learning purposes only
- Demonstrating end-to-end medical imaging pipelines
- NOT intended for clinical diagnosis or treatment planning

## Training data
BraTS 2023 PED training set — 79 patients after 80/20 split.
Pediatric patients with brain tumors across multiple institutions.
Data access: https://www.synapse.org/Synapse:syn51514105

## Evaluation data
20 held-out validation patients from the same dataset.
Same patient population, same scanner types.

## Performance
| Metric | Score |
|---|---|
| WT Dice | 0.869 |
| TC Dice | 0.414 (bimodal — see README) |
| ET Dice | 0.512 |
| Mean Dice | 0.598 |

## Known limitations
- Small training set (79 patients)
- TC predictions unreliable when TC is absent
- Center-patch inference misses tumors outside center region
- Not tested on data from scanners outside training distribution

## Ethical considerations
This model must not be used for clinical decisions.
Errors in tumor segmentation could affect treatment planning.
All predictions should be reviewed by qualified radiologists.