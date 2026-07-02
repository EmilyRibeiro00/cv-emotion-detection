"""
emotion_cnn.py
--------------
Modelo de classificação de emoções com backbone configurável.

Suporta três backbones pré-treinados no ImageNet:
  • efficientnet_b0   – 1 280 canais, compacto e eficiente
  • resnet50          – 2 048 canais, arquitetura residual clássica
  • mobilenet_v3_large – 960 canais, otimizado para velocidade

Seguindo o conceito da AnyNet, os parâmetros arquiteturais
(backbone, hidden_dim) são separados dos hiperparâmetros de treino
(lr, dropout, weight_decay) e podem ser pesquisados pelo Optuna.

Descongelamento progressivo (igual para todos os backbones):
  Fase 1 – só a cabeça treina; backbone completamente congelado.
  Fase 2 – desbloqueia o último grupo de blocos do backbone + cabeça.
  Fase 3 – rede inteira com taxa de aprendizado muito baixa.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
    resnet50,
)

SUPPORTED_BACKBONES: Tuple[str, ...] = (
    "efficientnet_b0",
    "resnet50",
    "mobilenet_v3_large",
    "ghostnet",        # requer: pip install timm
)

_BACKBONE_OUT_FEATURES: Dict[str, int] = {
    "efficientnet_b0":    1280,
    "resnet50":           2048,
    "mobilenet_v3_large": 960,
    "ghostnet":           1280,  # ghostnet_100 via timm
}


# ---------------------------------------------------------------------------
# Cabeça classificadora
# ---------------------------------------------------------------------------

class EmotionClassifier(nn.Module):
    """Cabeça classificadora acoplada ao topo de qualquer backbone.

    Parâmetro arquitetural: hidden_dim controla a capacidade da cabeça
    e é um dos eixos pesquisados pelo Optuna (conceito AnyNet).

    Args:
        in_features: Tamanho do vetor de características (depende do backbone).
        hidden_dim:  Unidades na camada oculta — parâmetro arquitetural.
        num_classes: Número de emoções de saída.
        dropout1:    Dropout logo após o pooling global.
        dropout2:    Dropout após a primeira camada linear.
    """

    def __init__(
        self,
        in_features: int = 1280,
        hidden_dim: int = 512,
        num_classes: int = 7,
        dropout1: float = 0.4,
        dropout2: float = 0.3,
    ) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout1),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# ---------------------------------------------------------------------------
# Modelo principal
# ---------------------------------------------------------------------------

class EmotionCNN(nn.Module):
    """CNN de classificação de emoções com backbone configurável.

    A escolha de backbone e hidden_dim são parâmetros arquiteturais
    (no espírito da AnyNet) que podem ser pesquisados pelo Optuna,
    ao contrário de lr/dropout que são apenas hiperparâmetros de treino.

    Args:
        backbone:    Um de SUPPORTED_BACKBONES.
        num_classes: Número de emoções.
        dropout1:    Dropout após o pooling global.
        dropout2:    Dropout após a primeira camada linear da cabeça.
        hidden_dim:  Unidades na camada oculta (parâmetro arquitetural).
        pretrained:  Carrega pesos pré-treinados no ImageNet.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        num_classes: int = 7,
        dropout1: float = 0.4,
        dropout2: float = 0.3,
        hidden_dim: int = 512,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"backbone deve ser um de {SUPPORTED_BACKBONES}; recebeu {backbone!r}"
            )
        self.backbone_name = backbone
        out_features, phase2_modules = self._build_backbone(backbone, pretrained)
        self._phase2_modules: List[nn.Module] = phase2_modules

        self.classifier = EmotionClassifier(
            in_features=out_features,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout1=dropout1,
            dropout2=dropout2,
        )
        self._freeze_backbone()

    # ------------------------------------------------------------------
    # Construção do backbone
    # ------------------------------------------------------------------

    def _build_backbone(
        self, name: str, pretrained: bool
    ) -> Tuple[int, List[nn.Module]]:
        """Monta feature_extractor + pooling e retorna (out_features, módulos_fase2)."""
        if name == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            base = efficientnet_b0(weights=weights)
            self.feature_extractor = base.features   # Sequential de 9 blocos (0-8)
            self.pooling = base.avgpool              # AdaptiveAvgPool2d(1)
            # Fase 2: desbloqueia os 3 últimos blocos MBConv + conv de topo
            phase2 = list(base.features.children())[-3:]
            return 1280, phase2

        elif name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            base = resnet50(weights=weights)
            # Agrupa todas as camadas num Sequential genérico (sem o fc original)
            self.feature_extractor = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            self.pooling = nn.AdaptiveAvgPool2d(1)
            # Fase 2: desbloqueia apenas o último bloco residual (layer4)
            phase2 = [base.layer4]
            return 2048, phase2

        elif name == "mobilenet_v3_large":
            weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            base = mobilenet_v3_large(weights=weights)
            self.feature_extractor = base.features
            self.pooling = base.avgpool
            # Fase 2: desbloqueia os 3 últimos blocos InvertedResidual
            phase2 = list(base.features.children())[-3:]
            return 960, phase2

        else:  # ghostnet
            try:
                import timm
            except ImportError:
                raise ImportError(
                    "GhostNet requer o pacote 'timm'. Instale com: pip install timm"
                )
            # num_classes=0 remove a cabeça original; o timm já aplica
            # global average pool e retorna vetor flat (B, 1280)
            base = timm.create_model(
                "ghostnet_100",
                pretrained=pretrained,
                num_classes=0,
                global_pool="avg",
            )
            # Como o timm já faz o pooling internamente, usamos Identity aqui.
            # Em forward(): feature_extractor → (B,1280) flat, pooling=no-op,
            # flatten=no-op em tensor 2D, classifier funciona normalmente.
            self.feature_extractor = base
            self.pooling = nn.Identity()
            # Fase 2: descongela o último grupo de blocos + conv de topo
            phase2: List[nn.Module] = [base.blocks[-1]]
            if hasattr(base, "conv_head"):
                phase2.append(base.conv_head)
            if hasattr(base, "bn2"):
                phase2.append(base.bn2)
            return int(base.num_features), phase2

    # ------------------------------------------------------------------
    # Passagem direta
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        x = self.pooling(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    # ------------------------------------------------------------------
    # Controle do descongelamento progressivo
    # ------------------------------------------------------------------

    def _freeze_backbone(self) -> None:
        """Congela todos os parâmetros do extrator de características."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        for param in self.pooling.parameters():
            param.requires_grad = False

    def _unfreeze_modules(self, modules: List[nn.Module]) -> None:
        """Descongela os módulos indicados."""
        for m in modules:
            for param in m.parameters():
                param.requires_grad = True

    def set_phase(self, phase: int) -> None:
        """Aplica a fase de descongelamento progressivo.

        Fase 1 – só a cabeça; backbone congelado.
        Fase 2 – desbloqueia o último grupo de blocos + cabeça.
        Fase 3 – tudo desbloqueado com lr muito baixo.

        Args:
            phase: 1, 2 ou 3.
        """
        if phase == 1:
            self._freeze_backbone()
            for param in self.classifier.parameters():
                param.requires_grad = True
        elif phase == 2:
            self._freeze_backbone()
            self._unfreeze_modules(self._phase2_modules)
            for param in self.classifier.parameters():
                param.requires_grad = True
        elif phase == 3:
            for param in self.parameters():
                param.requires_grad = True
        else:
            raise ValueError(f"phase deve ser 1, 2 ou 3; recebeu {phase}")

    # ------------------------------------------------------------------
    # Grupos de parâmetros para o otimizador
    # ------------------------------------------------------------------

    def get_parameter_groups(
        self,
        head_lr: float,
        backbone_lr: float,
        weight_decay: float = 1e-4,
    ) -> List[Dict]:
        """Retorna grupos de parâmetros com taxas de aprendizado separadas.

        A cabeça usa lr maior (aprende do zero); o backbone usa lr menor
        (ajusta suavemente sem esquecer o que aprendeu no ImageNet).
        """
        head_params = list(self.classifier.parameters())
        head_ids = {id(p) for p in head_params}

        backbone_params = [
            p for p in self.feature_extractor.parameters()
            if p.requires_grad and id(p) not in head_ids
        ]

        groups: List[Dict] = []
        if backbone_params:
            groups.append({
                "params": backbone_params,
                "lr": backbone_lr,
                "weight_decay": weight_decay,
            })
        groups.append({
            "params": head_params,
            "lr": head_lr,
            "weight_decay": weight_decay,
        })
        return groups

    # ------------------------------------------------------------------
    # Informações
    # ------------------------------------------------------------------

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def phase_summary(self) -> str:
        trainable = self.trainable_parameter_count()
        total = self.total_parameter_count()
        return (
            f"EmotionCNN[{self.backbone_name}] | total={total:,} | "
            f"ativos={trainable:,} | congelados={total - trainable:,}"
        )

    def __repr__(self) -> str:
        return (
            f"EmotionCNN(\n"
            f"  backbone={self.backbone_name}\n"
            f"  head={self.classifier}\n"
            f"  {self.phase_summary()}\n"
            f")"
        )


# ---------------------------------------------------------------------------
# Fábrica a partir do config.yaml
# ---------------------------------------------------------------------------

def build_model(
    cfg: dict,
    pretrained: bool = True,
    backbone: Optional[str] = None,
    hidden_dim: Optional[int] = None,
) -> EmotionCNN:
    """Constrói um EmotionCNN a partir do dicionário de configuração.

    Args:
        cfg:        Dicionário carregado do config.yaml.
        pretrained: Carrega pesos pré-treinados no ImageNet.
        backbone:   Sobrescreve model.backbone do config (usado no loop multi-modelo).
        hidden_dim: Sobrescreve model.hidden_dim do config (usado pelo Optuna).

    Returns:
        EmotionCNN inicializado na Fase 1 (backbone congelado).
    """
    model_cfg = cfg["model"]
    model = EmotionCNN(
        backbone=backbone or model_cfg.get("backbone", "efficientnet_b0"),
        num_classes=int(model_cfg["num_classes"]),
        dropout1=float(model_cfg["dropout1"]),
        dropout2=float(model_cfg["dropout2"]),
        hidden_dim=int(hidden_dim or model_cfg.get("hidden_dim", 512)),
        pretrained=pretrained,
    )
    model.set_phase(1)
    return model
