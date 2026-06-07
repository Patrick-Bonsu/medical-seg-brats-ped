import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class RandomFlip:
    def __init__(self, axes=(0, 1, 2), p=0.5):
        self.axes = axes
        self.p    = p

    def __call__(self, image, mask):
        for axis in self.axes:
            if np.random.random() < self.p:
                image = np.flip(image, axis=axis + 1).copy()
                mask  = np.flip(mask,  axis=axis + 1).copy()
        return image, mask


class RandomRotate90:
    def __init__(self, axes=(0, 1), p=0.5):
        self.axes = axes
        self.p    = p

    def __call__(self, image, mask):
        if np.random.random() < self.p:
            k = np.random.randint(1, 4)
            image = np.rot90(image, k=k,
                             axes=(self.axes[0]+1, self.axes[1]+1)).copy()
            mask  = np.rot90(mask,  k=k,
                             axes=(self.axes[0]+1, self.axes[1]+1)).copy()
        return image, mask


class RandomIntensityScale:
    def __init__(self, scale_range=(0.9, 1.1), p=0.5):
        self.scale_range = scale_range
        self.p           = p

    def __call__(self, image, mask):
        if np.random.random() < self.p:
            scale = np.random.uniform(*self.scale_range)
            image = image * scale
        return image, mask


class RandomIntensityShift:
    def __init__(self, shift_range=(-0.1, 0.1), p=0.5):
        self.shift_range = shift_range
        self.p           = p

    def __call__(self, image, mask):
        if np.random.random() < self.p:
            shift = np.random.uniform(*self.shift_range)
            image = image + shift
        return image, mask


class ElasticDeformation:
    def __init__(self, alpha=15, sigma=3, p=0.5):
        self.alpha = alpha
        self.sigma = sigma
        self.p     = p

    def __call__(self, image, mask):
        if np.random.random() > self.p:
            return image, mask

        shape = image.shape[1:]

        dx = gaussian_filter(np.random.randn(*shape) * self.alpha, self.sigma)
        dy = gaussian_filter(np.random.randn(*shape) * self.alpha, self.sigma)
        dz = gaussian_filter(np.random.randn(*shape) * self.alpha, self.sigma)

        x, y, z = np.meshgrid(
            np.arange(shape[0]),
            np.arange(shape[1]),
            np.arange(shape[2]),
            indexing="ij"
        )
        coords = [
            np.clip(x + dx, 0, shape[0]-1),
            np.clip(y + dy, 0, shape[1]-1),
            np.clip(z + dz, 0, shape[2]-1),
        ]

        deformed_image = np.zeros_like(image)
        for ch in range(image.shape[0]):
            deformed_image[ch] = map_coordinates(
                image[ch], coords, order=1, mode="reflect"
            )

        deformed_mask = np.zeros_like(mask)
        for ch in range(mask.shape[0]):
            deformed_mask[ch] = map_coordinates(
                mask[ch], coords, order=0, mode="reflect"
            )

        return deformed_image, deformed_mask


def get_train_transforms():
    return Compose([
        RandomFlip(axes=(0, 1, 2), p=0.5),
        RandomRotate90(axes=(0, 1), p=0.5),
        ElasticDeformation(alpha=15, sigma=3, p=0.3),
        RandomIntensityScale(scale_range=(0.9, 1.1), p=0.5),
        RandomIntensityShift(shift_range=(-0.1, 0.1), p=0.5),
    ])


def get_val_transforms():
    return None
