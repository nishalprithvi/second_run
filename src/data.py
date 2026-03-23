import json
from pathlib import Path
from typing import Dict, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class Food11FlatDataset(Dataset):
    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = sorted([p for p in self.root.glob("*.jpg")])
        if not self.samples:
            raise RuntimeError(f"No JPG files found in {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path = self.samples[idx]
        label = int(path.name.split("_")[0])
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transforms(mean: Tuple[float, float, float], std: Tuple[float, float, float], image_size: int = 100):
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=12, padding_mode="constant"),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf


def compute_mean_std(train_root: str, image_size: int = 100, batch_size: int = 128, num_workers: int = 4):
    tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
    dataset = Food11FlatDataset(train_root, transform=tf)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    channel_sum = torch.zeros(3)
    channel_sq_sum = torch.zeros(3)
    num_pixels = 0

    for images, _ in loader:
        b, c, h, w = images.shape
        pixels = b * h * w
        channel_sum += images.sum(dim=(0, 2, 3))
        channel_sq_sum += (images ** 2).sum(dim=(0, 2, 3))
        num_pixels += pixels

    mean = channel_sum / num_pixels
    std = torch.sqrt(channel_sq_sum / num_pixels - mean ** 2)
    return mean.tolist(), std.tolist(), len(dataset)


def write_preprocessing_stats(out_path: str, mean, std, train_size: int, image_size: int):
    payload: Dict[str, object] = {
        "image_size": image_size,
        "train_size": train_size,
        "mean": mean,
        "std": std,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
