"""CIFAR-10 loading from the official *binary* release (no pickle), plus per-rank sharding.

Each record in data_batch_N.bin is 1 label byte + 3072 pixel bytes (3x32x32, channel-major).
If the dataset is missing, a synthetic CIFAR-shaped dataset is used so every benchmark still runs.
"""
import os
import numpy as np
import torch

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)


def _read_bin(path):
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, 3073)
    return raw[:, 1:].reshape(-1, 3, 32, 32), raw[:, 0].astype(np.int64)


def load_cifar10(root="data/cifar-10-batches-bin", synthetic_n=0):
    """Return (x_train, y_train, x_test, y_test). Images stay uint8 (150 MB for the training set,
    not 600 MB as float32) and are normalised per batch by normalise(); with 8 ranks per machine
    this is the difference between fitting in RAM and the kernel's OOM killer."""
    if synthetic_n or not os.path.exists(os.path.join(root, "data_batch_1.bin")):
        n = synthetic_n or 10000
        g = np.random.default_rng(0)
        xtr = g.integers(0, 256, (n, 3, 32, 32), dtype=np.uint8); ytr = g.integers(0, 10, n)
        xte = g.integers(0, 256, (n // 5, 3, 32, 32), dtype=np.uint8); yte = g.integers(0, 10, n // 5)
    else:
        parts = [_read_bin(os.path.join(root, f"data_batch_{i}.bin")) for i in range(1, 6)]
        xtr = np.concatenate([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
        xte, yte = _read_bin(os.path.join(root, "test_batch.bin"))

    t = torch.from_numpy
    return t(np.ascontiguousarray(xtr)), t(np.asarray(ytr)), t(np.ascontiguousarray(xte)), t(np.asarray(yte))


_MEAN_T, _STD_T = torch.from_numpy(MEAN), torch.from_numpy(STD)


def normalise(xb_uint8):
    """uint8 NCHW batch -> normalised float32 batch."""
    return (xb_uint8.float().div_(255.0) - _MEAN_T) / _STD_T


class ShardedLoader:
    """Like DistributedSampler + DataLoader for in-memory tensors.

    Every epoch all ranks shuffle with the same seed (seed + epoch), then rank r takes
    indices r, r+P, r+2P, ... so shards never overlap. drop_last keeps step counts equal
    on every rank (an unequal count would hang the all-reduce).
    """

    def __init__(self, x, y, batch_size, rank, world, seed=0, flip=True):
        self.x, self.y, self.bs, self.rank, self.world, self.seed, self.flip = x, y, batch_size, rank, world, seed, flip
        self.epoch = 0
        self.skip = 0  # batches to skip in the next epoch (mid-epoch resume)
        self.steps_per_epoch = (len(x) // world) // batch_size

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        idx = torch.randperm(len(self.x), generator=g)[self.rank::self.world]
        skip, self.skip = self.skip, 0
        for s in range(self.steps_per_epoch):
            b = idx[s * self.bs:(s + 1) * self.bs]
            if s < skip:
                if self.flip:
                    torch.rand(len(b), generator=g)  # keep the flip sequence aligned
                continue
            xb = normalise(self.x[b])
            if self.flip:  # cheap augmentation: random horizontal flip
                m = torch.rand(len(b), generator=g) < 0.5
                xb[m] = xb[m].flip(3)
            yield xb, self.y[b]

    def __len__(self):
        return self.steps_per_epoch
