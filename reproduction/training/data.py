"""Uniform sampling from the full dSprites grid."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

ARCHIVE_NAME = "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
ARCHIVE_URL = f"https://raw.githubusercontent.com/google-deepmind/dsprites-dataset/master/{ARCHIVE_NAME}"
FACTOR_NAMES = ("shape", "scale", "orientation", "posX", "posY")
SHAPE_NAMES = ("square", "ellipse", "heart")
NUM_IMAGES = 737_280


class DSprites:
    """Keep the binary images packed in RAM and unpack only selected batches."""

    def __init__(self, path: Path, *, shape: str | None = None):
        self.path = Path(path)
        self.start, self.stop = 0, NUM_IMAGES
        if shape is not None:
            block_size = NUM_IMAGES // len(SHAPE_NAMES)
            self.start = SHAPE_NAMES.index(shape) * block_size
            self.stop = self.start + block_size
        self._packed = np.empty((NUM_IMAGES, 64, 8), dtype=np.uint8)
        with ZipFile(self.path) as archive, archive.open("imgs.npy") as images:
            version = np.lib.format.read_magic(images)
            if version != (1, 0):
                raise ValueError(f"Unsupported dSprites image NPY header version: {version}")
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(images)
            if shape != (NUM_IMAGES, 64, 64) or fortran_order or dtype not in (np.uint8, np.bool_):
                raise ValueError(f"Expected full dSprites with {NUM_IMAGES} binary 64×64 images")
            for start in range(0, NUM_IMAGES, 4096):
                stop = min(start + 4096, NUM_IMAGES)
                chunk = np.frombuffer(images.read((stop - start) * 64 * 64), dtype=dtype)
                self._packed[start:stop] = np.packbits(
                    chunk.reshape(stop - start, 64, 64), axis=-1
                )

    def images(self, indices: np.ndarray) -> torch.Tensor:
        pixels = np.unpackbits(self._packed[indices], axis=-1)
        return torch.from_numpy(pixels[:, None]).float()

    def sample(self, rng: np.random.Generator, batch_size: int) -> torch.Tensor:
        return self.images(self.sample_indices(rng, batch_size))

    def sample_indices(self, rng: np.random.Generator, batch_size: int) -> np.ndarray:
        return rng.integers(self.start, self.stop, size=batch_size)

    def factor_classes(self) -> np.ndarray:
        """Return the five varying integer factor classes in archive row order."""
        with np.load(self.path, allow_pickle=False) as archive:
            return archive["latents_classes"][:, 1:].copy()
