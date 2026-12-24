"""ResNet34 U-Net, train-only augmentation and loss."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.models import resnet34, ResNet34_Weights
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import to_tensor, normalize

from core import IGNORE, LUT, VOC_IDS

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ConvBlock(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.enc1, self.enc2 = backbone.layer1, backbone.layer2
        self.enc3, self.enc4 = backbone.layer3, backbone.layer4
        self.ups = nn.ModuleList(nn.ConvTranspose2d(c, c, 2, stride=2) for c in (512, 256, 128, 64))
        self.dec3, self.dec2 = ConvBlock(512 + 256, 256), ConvBlock(256 + 128, 128)
        self.dec1, self.dec0 = ConvBlock(128 + 64, 64), ConvBlock(64 + 64, 32)
        self.head = nn.ConvTranspose2d(32, len(VOC_IDS), 2, stride=2)

    def forward(self, image):
        s = self.stem(image)
        a = self.enc1(self.pool(s))
        b = self.enc2(a)
        c = self.enc3(b)
        x = self.enc4(c)
        for up, skip, decoder in zip(self.ups, (c, b, a, s), (self.dec3, self.dec2, self.dec1, self.dec0)):
            x = up(x)
            x = decoder(torch.cat((x, skip), dim=1))
        return self.head(x)


def image_tensor(image):
    return normalize(to_tensor(image), MEAN, STD)


def letterbox(image, size):
    """Preserve aspect ratio, put content at top-left; return size for unpadding."""
    scale = size / max(image.size)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    canvas = Image.new("RGB", (size, size), tuple(round(c * 255) for c in MEAN))
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (0, 0))
    return image_tensor(canvas), (h, w)


class PaintingDataset(Dataset):
    def __init__(self, root, records, size):
        self.root, self.records, self.size = Path(root), records, size
        self.jitter = ColorJitter(brightness=.2, contrast=.2, saturation=.25, hue=.025)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / "train" / record["image"]) as source:
            image = source.convert("RGB")
        with Image.open(self.root / record["label"]) as source:
            mask = Image.fromarray(np.asarray(source).astype(np.uint8))
        if random.random() < .5:
            image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
        if random.random() < .8:
            image = self.jitter(image)
        if random.random() < .1:
            image = ImageOps.grayscale(image).convert("RGB")
        # Keep the entire painting: small/rare objects are not removed by random crops.
        scale = self.size * random.uniform(.75, 1.) / max(image.size)
        w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        x, y = random.randint(0, self.size - w), random.randint(0, self.size - h)
        canvas = Image.new("RGB", (self.size, self.size), tuple(round(c * 255) for c in MEAN))
        target = Image.new("L", (self.size, self.size), IGNORE)
        canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (x, y))
        target.paste(mask.resize((w, h), Image.Resampling.NEAREST), (x, y))
        return image_tensor(canvas), torch.from_numpy(LUT[np.asarray(target)])


def segmentation_loss(logits, target, class_weights=None):
    logits = logits.float()
    valid = target != IGNORE
    if not valid.any():
        return logits.sum() * 0
    ce = F.cross_entropy(logits, target, weight=class_weights, ignore_index=IGNORE, label_smoothing=.05)
    onehot = F.one_hot(target.masked_fill(~valid, 0), len(VOC_IDS)).permute(0, 3, 1, 2).float()
    onehot *= valid[:, None]
    probabilities = logits.softmax(1) * valid[:, None]
    intersection = (probabilities * onehot).sum((0, 2, 3))[1:]
    denominator = (probabilities + onehot).sum((0, 2, 3))[1:]
    present = onehot.sum((0, 2, 3))[1:] > 0
    # CE penalizes false positives for absent classes. Dice balances present foregrounds.
    dice = (1 - (2 * intersection + 1) / (denominator + 1))[present]
    return ce + (dice.mean() if present.any() else logits.sum() * 0)


@torch.inference_mode()
def probabilities_at_original_size(model, image, size, device, flip=False):
    tensor, (h, w) = letterbox(image, size)
    batch = tensor[None].to(device)
    probabilities = model(batch).float().softmax(1)
    if flip:
        flipped = model(batch.flip(-1)).float().softmax(1).flip(-1)
        probabilities = (probabilities + flipped) / 2
    probabilities = probabilities[:, :, :h, :w]
    probabilities = F.interpolate(probabilities, (image.height, image.width),
                                  mode="bilinear", align_corners=False)
    return probabilities[0, 1:].cpu().numpy()
