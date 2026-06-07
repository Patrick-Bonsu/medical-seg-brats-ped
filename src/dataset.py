import numpy as np
import nibabel as nib
from pathlib import Path
from torch.utils.data import Dataset
import torch

class BraTSDataset(Dataset):
    """
    Pytorch Dataset for BraTS-PED 2023.
    """

    def __init__(
            self,
            patient_dirs,
            patch_size=(128,128,128),
            tumor_sample_rate=0.8,
            transform=None,
            mode='train'
    ):
        self.patient_dirs = patient_dirs
        self.patch_size = patch_size
        self.tumor_sample_rate = tumor_sample_rate
        self.transform = transform
        self.mode = mode

    def __len__(self):
        return len(self.patient_dirs)
    
    def __getitem__(self, idx):
        patient_dir = self.patient_dirs[idx]

        # Load the image and label
        image, mask = self._load_patient(patient_dir)
        
        #normalize the image
        image = self._normalize(image)

        # Extract a random patch
        if self.mode == 'train':
            image, mask = self._extract_patch(image, mask)
        else:
            # For validation/test, we can use the center patch
            #to get deterministic validation results
            image, mask = self._extract_center_patch(image, mask)

        # convert labels to 3 binary channels
        mask = self._convert_to_binary_labels(mask)

        #apply augumentation for training
        if self.transform and self.mode == 'train':
            image, mask = self.transform(image, mask)

        # Convert to torch tensors
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).float()

        return image, mask
    
    def _load_patient(self, patient_dir):
        # Load all the modalities and the label
        # The four modalities becomes the 4 channels of the input image

        p = Path(patient_dir)
        name = p.name

        modalities = ['t1n', 't1c', 't2w', 't2f']
        volumes = []

        for mod in modalities: 
            vol = nib.load(p / f'{name}-{mod}.nii.gz').get_fdata(dtype=np.float32)
            volumes.append(vol)

        image = np.stack(volumes, axis=0)  # Shape: (4, H, W, D)
        mask = nib.load(p / f'{name}-seg.nii.gz').get_fdata(dtype=np.float32)  # Shape: (H, W, D)

        return image, mask
    
    def _normalize(self, image):
        # Normalize each modality independently using z-score normalization

        normalized = np.zeros_like(image)

        for ch in range(image.shape[0]): #for each modality
            channel = image[ch]
            brain_mask = channel > 0 # Consider only brain voxels for mean/std calculation

            if brain_mask.sum() == 0:
                # If there are no brain voxels, skip normalization for this channel
                continue

            mean = channel[brain_mask].mean()
            std = channel[brain_mask].std()

            if std == 0: 
                # If std is zero, set it to 1 to avoid division by zero
                std = 1.0
            
            normalized[ch][brain_mask] = (channel[brain_mask] - mean) / std

        return normalized
    
    def _extract_patch(self, image, mask):
        """
        Extract a random patch, biased toward tumor regions.

        WHY not random: With 99%+ background, a uniform random patch
        will almost always contain zero tumor voxels.
        The model would learn to predict background everywhere
        and get 99% accuracy — but zero medical usefulness.
        """
        ph, pw, pd = self.patch_size #patch dimensions
        _, H, W, D = image.shape #image dimensions

        # Find all tumor voxels
        tumor_voxels = np.argwhere(mask > 0)

        use_tumor_center = (
            len(tumor_voxels) > 0 and 
            np.random.rand() < self.tumor_sample_rate
        )

        if use_tumor_center:
            # pick a random tumor voxel as the center of the patch
            center = tumor_voxels[np.random.randint(len(tumor_voxels))]
        else:
            # pick a random center anywhere in the brain
            brain_voxels = np.argwhere(image[0] > 0)
            if len(brain_voxels) == 0:
                # If there are no brain voxels, fall back to random center
                center = np.array([H//2, W//2, D//2])
            else:
                center = brain_voxels[np.random.randint(len(brain_voxels))]
        
        # Calculate the patch boundaries
        x1 = int(np.clip(center[0]-ph//2, 0, H-ph))
        y1 = int(np.clip(center[1]-pw//2, 0, W-pw))
        z1 = int(np.clip(center[2]-pd//2, 0, D-pd))

        image_patch = image[:, x1:x1+ph, y1:y1+pw, z1:z1+pd]
        mask_patch = mask[x1:x1+ph, y1:y1+pw, z1:z1+pd]

        return image_patch, mask_patch
    
    def _extract_center_patch(self, image, mask):
        # For validation/test, we can use the center patch
        #to get reproducible validation results

        ph, pw, pd = self.patch_size #patch dimensions
        _, H, W, D = image.shape #image dimensions

        x1 = (H - ph) // 2
        y1 = (W - pw) // 2
        z1 = (D - pd) // 2

        image_patch = image[:, x1:x1+ph, y1:y1+pw, z1:z1+pd]
        mask_patch = mask[x1:x1+ph, y1:y1+pw, z1:z1+pd]

        return image_patch, mask_patch
    
    def _convert_to_binary_labels(self, mask):
        # Convert the 4-class mask to 3 binary channels
        # Class 1 (NCR/NET) -> Channel 0
        # Class 2 (ED) -> Channel 1
        # Class 3 (ET) -> Channel 2

        wt = (mask >=1).astype(np.float32) # whole tumor (NCR/NET + ED + ET)
        tc = (mask >=2).astype(np.float32) # tumor core (NCR/NET + ET)
        et = (mask ==3).astype(np.float32) # enhancing tumor (ET)

        return np.stack([wt, tc, et], axis=0) # Shape: (3, H, W, D)