"""End-to-end baselines: a small CNN from scratch and fine-tuned ImageNet networks."""

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

from .classifiers import seed_everything
from .data import FoodData

IMAGENET_NETS = ("resnet50", "efficientnet_b0", "vit_b_16")
IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
HALF_STATS = ([0.5] * 3, [0.5] * 3)


class FoodImages(Dataset):
    def __init__(self, data: FoodData, index: np.ndarray, transform):
        self.images, self.y, self.index, self.transform = data.images, data.y, index, transform

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        row = self.index[i]
        image = torch.from_numpy(np.array(self.images[row])).permute(2, 0, 1)
        return self.transform(image), int(self.y[row])


def make_transforms(size: int, stats):
    """Training (random crop + flip) and evaluation transforms for uint8 224 px images."""
    to_tensor = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(*stats)]
    train = [v2.RandomResizedCrop(size, scale=(0.6, 1), antialias=True), v2.RandomHorizontalFlip()]
    return v2.Compose(train + to_tensor), v2.Compose([v2.Resize(size, antialias=True), *to_tensor])


def scratch_cnn(n_classes: int) -> nn.Module:
    """Four Conv-BatchNorm-ReLU-MaxPool blocks, average pooling, dropout and one linear layer."""
    layers, channels = [], 3
    for width in (32, 64, 128, 256):
        layers += [
            nn.Conv2d(channels, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ]
        channels = width
    head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(channels, n_classes)]
    return nn.Sequential(*layers, *head)


def imagenet_net(name: str, n_classes: int) -> nn.Module:
    """A torchvision network with ImageNet weights and a new classification layer."""
    net = getattr(models, name)(weights="DEFAULT")
    if name.startswith("resnet"):
        net.fc = nn.Linear(net.fc.in_features, n_classes)
    elif name.startswith("efficientnet"):
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n_classes)
    else:
        net.heads.head = nn.Linear(net.heads.head.in_features, n_classes)
    return net


def train_network(
    build, data: FoodData, seed: int, transforms, epochs: int, lr: float, weight_decay: float = 0.0
) -> np.ndarray:
    """Train with AdamW (plain Adam when ``weight_decay`` is 0) and keep the epoch with the lowest val loss.

    Returns the probabilities of every image in a split.
    """
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    workers = (os.cpu_count() or 2) if amp else 0
    train_transform, eval_transform = transforms

    @torch.inference_mode()
    def logits(index: np.ndarray) -> torch.Tensor:
        model.eval()
        loader = DataLoader(FoodImages(data, index, eval_transform), batch_size=256, num_workers=workers)
        out = []
        for images, _ in loader:
            with torch.autocast(device, enabled=amp):
                out.append(model(images.to(device)).float().cpu())
        return torch.cat(out)

    loader = DataLoader(
        FoodImages(data, np.flatnonzero(data.train), train_transform),
        batch_size=64,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
    )
    model = build().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    val_index = np.flatnonzero(data.val)
    best_loss, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        for images, labels in loader:
            with torch.autocast(device, enabled=amp):
                loss = F.cross_entropy(model(images.to(device)), labels.to(device))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        val_loss = F.cross_entropy(logits(val_index), torch.tensor(data.y[val_index])).item()
        print(f"  seed {seed} epoch {epoch + 1}/{epochs}: val loss {val_loss:.3f}")
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    index = np.flatnonzero(data.train | data.val | data.test)
    probs = np.zeros((len(data.y), len(data.classes)), dtype=np.float32)
    probs[index] = F.softmax(logits(index), dim=-1).numpy()
    return probs
