"""Partie II - Architectures CNN (LeNet, variante améliorée / configurable) et MLP image."""

from __future__ import annotations

import torch
import torch.nn as nn


class LeNetFashion(nn.Module):
    """CNN inspiré de LeNet-5 adapté à Fashion-MNIST (1x28x28 -> 10 classes).

    Architecture :
        Conv(1->6, 5x5, p=2) -> ReLU -> AvgPool(2x2, s=2)     -> (6, 14, 14)
        Conv(6->16, 5x5, p=0) -> ReLU -> AvgPool(2x2, s=2)    -> (16, 5, 5)
        Flatten(400) -> FC(120) -> ReLU -> FC(84) -> ReLU -> FC(10)
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)


class FlexibleCNN(nn.Module):
    """Variante améliorée de LeNet, paramétrable pour les études d'ablation (Étape II.4).

    Permet de faire varier un seul facteur à la fois :
    - padding     : 0 (valid) vs 1 (same pour k=3)
    - conv_stride : 1 (avec pooling) vs 2 (sous-échantillonnage par stride)
    - pool_type   : 'max', 'avg', ou 'none'
    - channels    : nombre de filtres par bloc, ex. (16, 32) vs (32, 64)
    - use_1x1     : ajoute une convolution 1x1 de projection/mélange inter-canaux
                    (c2 -> c2 // 2) avant le classifieur (goulot d'étranglement)
    """

    def __init__(
        self,
        channels: tuple[int, int] = (32, 64),
        kernel_size: int = 3,
        padding: int = 1,
        conv_stride: int = 1,
        pool_type: str = "max",
        use_1x1: bool = True,
        use_bn: bool = True,
        dropout: float = 0.25,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        c1, c2 = channels

        def make_pool() -> nn.Module:
            if pool_type == "max":
                return nn.MaxPool2d(kernel_size=2, stride=2)
            if pool_type == "avg":
                return nn.AvgPool2d(kernel_size=2, stride=2)
            if pool_type == "none":
                return nn.Identity()
            raise ValueError(f"pool_type inconnu : {pool_type}")

        def make_block(in_c: int, out_c: int) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=conv_stride, padding=padding, bias=not use_bn),
            ]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU())
            layers.append(make_pool())
            return nn.Sequential(*layers)

        self.block1 = make_block(1, c1)
        self.block2 = make_block(c1, c2)

        # Convolution 1x1 optionnelle : mélange inter-canaux + réduction de dimension (goulot)
        if use_1x1:
            c_neck = max(c2 // 2, 8)
            neck_layers: list[nn.Module] = [nn.Conv2d(c2, c_neck, kernel_size=1, bias=not use_bn)]
            if use_bn:
                neck_layers.append(nn.BatchNorm2d(c_neck))
            neck_layers.append(nn.ReLU())
            self.conv1x1: nn.Module = nn.Sequential(*neck_layers)
        else:
            self.conv1x1 = nn.Identity()

        # Détermination exacte de la dimension aplatie par passage factice (1, 1, 28, 28)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            feat = self.conv1x1(self.block2(self.block1(dummy)))
            self.feature_shape = tuple(feat.shape[1:])
            flat_dim = int(feat.numel())

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.conv1x1(x)
        return self.classifier(x)

    @torch.no_grad()
    def extract_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Retourne les cartes de caractéristiques intermédiaires pour la visualisation."""
        self.eval()
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.conv1x1(f2)
        return {"block1": f1, "block2": f2, "conv1x1": f3}


class ImageMLP(nn.Module):
    """MLP simple pour Fashion-MNIST (comparaison directe avec le CNN sur le même split)."""

    def __init__(
        self,
        in_features: int = 28 * 28,
        hidden_dims: tuple[int, int] = (256, 128),
        dropout: float = 0.2,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, h1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
