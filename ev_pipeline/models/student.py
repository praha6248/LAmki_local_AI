"""Path A: lightweight visual embedding network (ResNet18-D + CBAM).

ResNet-D replaces the strided 1x1 shortcut convolution by average pooling
followed by a 1x1 convolution, so small and distant beacons are not skipped
during downsampling. CBAM (channel + spatial attention) is inserted after the
third and fourth stages; the stage-3 spatial attention map is returned so it
can be supervised by the OpenCV flash mask during training.

An optional multi-prototype (sub-center cosine) classification head handles
multi-modal vehicle classes (marked vs. unmarked police, cars vs. trucks).
"""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import nn

from ..edge import EMBED_DIM
from ..labels import VEHICLE_TYPES

INPUT_SIZE = 160
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ChannelAttention(nn.Module):
    """CBAM channel attention: shared MLP over average and max pooled features."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        """Create the shared bottleneck MLP."""
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-channel gates in ``(0, 1)``."""
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    """CBAM spatial attention: 7x7 convolution over channel mean and max maps."""

    def __init__(self, kernel_size: int = 7) -> None:
        """Create the spatial convolution."""
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial attention logits of shape ``(B, 1, H, W)``."""
        pooled = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return self.conv(pooled)


class CBAM(nn.Module):
    """Convolutional Block Attention Module with a residual connection."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        """Create channel and spatial attention submodules."""
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the refined features and the spatial attention logits."""
        y = x * self.channel(x)
        logits = self.spatial(y)
        y = y * torch.sigmoid(logits)
        # Residual form keeps the pretrained backbone stable at initialisation.
        return x + y, logits


class SubCenterClassifier(nn.Module):
    """Multi-prototype cosine classifier pooling ``K`` sub-centers per class."""

    def __init__(self, embed_dim: int, num_classes: int, subcenters: int = 3) -> None:
        """Create normalised class prototypes of shape ``(C * K, D)``."""
        super().__init__()
        self.num_classes = num_classes
        self.subcenters = subcenters
        self.weight = nn.Parameter(torch.empty(num_classes * subcenters, embed_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, scaled_emb: torch.Tensor) -> torch.Tensor:
        """Return class logits by taking the best-matching sub-center per class."""
        w = F.normalize(self.weight, dim=1)
        sim = F.linear(scaled_emb, w)
        return sim.view(-1, self.num_classes, self.subcenters).amax(dim=2)


class StudentNet(nn.Module):
    """ResNet18-D/CBAM student producing an L2-normalised embedding.

    In training mode the forward pass additionally returns class logits, a
    projection to the teacher space and the spatial attention logits. The
    exported inference graph only returns the embedding (see
    :class:`EmbeddingExport`).
    """

    def __init__(
        self,
        backbone: str = "resnet18d",
        embed_dim: int = EMBED_DIM,
        teacher_dim: int = 768,
        num_classes: int = len(VEHICLE_TYPES),
        pretrained: bool = True,
        subcenters: int = 1,
    ) -> None:
        """Build the backbone, attention blocks and heads."""
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        channels = [info["num_chs"] for info in self.backbone.feature_info][-4:]
        self.cbam3 = CBAM(channels[2])
        self.cbam4 = CBAM(channels[3])
        self.neck = nn.Sequential(
            nn.Linear(channels[3], 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embed_dim),
        )
        self.subcenters = subcenters
        if subcenters > 1:
            self.classifier: nn.Module = SubCenterClassifier(embed_dim, num_classes, subcenters)
        else:
            self.classifier = nn.Linear(embed_dim, num_classes)
        self.distill_proj = nn.Sequential(nn.Linear(channels[3], 1024), nn.GELU(), nn.Linear(1024, teacher_dim))
        self.embed_dim = embed_dim

    def features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pooled backbone features and the stage-3 attention logits."""
        b = self.backbone
        x = b.maxpool(b.act1(b.bn1(b.conv1(x))))
        f3 = b.layer3(b.layer2(b.layer1(x)))
        f3, att3 = self.cbam3(f3)
        f4, _ = self.cbam4(b.layer4(f3))
        pooled = F.adaptive_avg_pool2d(f4, 1).flatten(1)
        return pooled, att3

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the network and return all training outputs."""
        pooled, att3 = self.features(x)
        emb = F.normalize(self.neck(pooled), dim=1)
        return {
            "embedding": emb,
            "logits": self.classifier(emb * 16.0),
            "distill": self.distill_proj(pooled),
            "attention": att3,
        }


class EmbeddingExport(nn.Module):
    """Inference wrapper returning only the embedding (for OpenVINO/NPU)."""

    def __init__(self, student: StudentNet) -> None:
        """Wrap a trained student."""
        super().__init__()
        self.student = student

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the L2-normalised embedding for normalised RGB input."""
        pooled, _ = self.student.features(x)
        return F.normalize(self.student.neck(pooled), dim=1)
