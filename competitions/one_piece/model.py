import open_clip
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from PIL import Image, ImageOps

MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]


def read_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(background, image).convert("RGB")


def image_transform():
    return T.Compose([
        T.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(), T.Normalize(MEAN, STD)])


def make_encoder(pretrained, cache_dir):
    model = open_clip.create_model(
        "ViT-L-14", pretrained="openai" if pretrained else None,
        force_quick_gelu=True, cache_dir=str(cache_dir))
    return model.visual


class RBFHead(nn.Module):
    def __init__(self, centres, sigma=1.0):
        super().__init__()
        self.register_buffer("centres", centres)
        self.sigma = sigma
        self.linear = nn.Linear(len(centres), 18, bias=False)

    def forward(self, features):
        kernel = ((features @ self.centres.T - 1) / self.sigma ** 2).exp()
        return self.linear(kernel)


def fit_head(features, target, alpha=0.001, sigma=1.0):
    values = features.double()
    kernel = ((values @ values.T - 1) / sigma ** 2).exp()
    labels = F.one_hot(target, 18).double()
    coefficients = torch.linalg.solve(kernel + alpha * torch.eye(len(values), dtype=torch.float64), labels)
    head = RBFHead(features.clone(), sigma)
    with torch.no_grad():
        head.linear.weight.copy_(coefficients.T.float())
    return head


class CharacterClassifier(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, images):
        features = F.normalize(self.encoder(images), dim=1)
        return self.head(features)
