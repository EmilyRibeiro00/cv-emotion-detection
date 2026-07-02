"""
preprocessing.py
----------------
Funções de pré-processamento de imagem usadas pelo dataset, pelo datamodule
e pelo pipeline de inferência em tempo real.

O que este arquivo faz:
  - Converte imagens em escala de cinza para RGB (as imagens do FERPlus são
    48x48 pixels em cinza; a EfficientNet espera 3 canais de cor)
  - Redimensiona para 224x224 pixels (tamanho esperado pela EfficientNet-B0)
  - Normaliza os pixels com a média e desvio-padrão do ImageNet
    (necessário porque a EfficientNet foi pré-treinada nesses valores)
  - Monta os pipelines de transformação para treino, validação e inferência
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# ---------------------------------------------------------------------------
# Média e desvio-padrão do ImageNet — usados para normalizar as imagens
# antes de passá-las para a EfficientNet pré-treinada.
# Sem essa normalização, a rede "vê" imagens num intervalo de valores
# diferente do que foi treinada e performa muito pior.
# ---------------------------------------------------------------------------
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Tamanho original das imagens do FERPlus (48x48 pixels em cinza)
FERPLUS_RAW_SIZE: int = 48
# Tamanho que a EfficientNet-B0 espera receber
TARGET_SIZE: int = 224


# ---------------------------------------------------------------------------
# Funções de conversão de pixel
# ---------------------------------------------------------------------------

def gray_pixel_string_to_array(pixel_string: str) -> np.ndarray:
    """Converte a string de pixels do CSV do FER para um array numpy 2D.

    O CSV original do FER armazena cada imagem como uma sequência de números
    separados por espaço (ex: "23 45 67 ..."). Esta função transforma essa
    string numa matriz 48x48 de valores de 0 a 255.

    Args:
        pixel_string: Valores separados por espaço, ex: "23 45 67 ...".

    Returns:
        Array numpy uint8 de forma (48, 48).
    """
    pixels = np.fromstring(pixel_string, dtype=np.uint8, sep=" ")
    return pixels.reshape(FERPLUS_RAW_SIZE, FERPLUS_RAW_SIZE)


def array_to_pil_rgb(gray_array: np.ndarray) -> Image.Image:
    """Converte uma imagem em cinza (H, W) para uma imagem PIL colorida (RGB).

    A EfficientNet espera 3 canais (R, G, B). Como as imagens do FERPlus são
    em cinza, simplesmente copiamos o canal único para os três canais —
    isso é o suficiente para a rede funcionar com os pesos pré-treinados.

    Args:
        gray_array: Array numpy de forma (H, W) com valores 0-255.

    Returns:
        Imagem PIL no modo RGB.
    """
    pil_gray = Image.fromarray(gray_array, mode="L")
    return pil_gray.convert("RGB")


def pil_to_rgb(image: Image.Image) -> Image.Image:
    """Garante que qualquer imagem PIL seja retornada no formato RGB.

    Imagens podem estar em outros modos (tons de cinza, RGBA, paleta...).
    Esta função converte tudo para RGB de forma segura.

    Args:
        image: Qualquer imagem PIL.

    Returns:
        Imagem PIL no modo RGB.
    """
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


# ---------------------------------------------------------------------------
# Normalização
# ---------------------------------------------------------------------------

def get_normalize_transform() -> transforms.Normalize:
    """Retorna a transformação de normalização com os valores do ImageNet.

    Normalizar significa subtrair a média e dividir pelo desvio-padrão,
    canal a canal. Isso coloca os pixels numa faixa que a EfficientNet
    pré-treinada "conhece".

    Returns:
        Transformação ``Normalize`` do torchvision.
    """
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Desfaz a normalização do ImageNet para visualizar a imagem original.

    Útil quando você quer exibir ou salvar uma imagem que já foi normalizada.

    Args:
        tensor: Tensor normalizado de forma (C, H, W) ou (B, C, H, W).

    Returns:
        Tensor com pixels aproximadamente em [0, 1].
    """
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device)

    if tensor.ndim == 4:          # tem dimensão de lote (B, C, H, W)
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    else:                         # imagem única (C, H, W)
        mean = mean.view(3, 1, 1)
        std = std.view(3, 1, 1)

    return tensor * std + mean


# ---------------------------------------------------------------------------
# Pipelines de transformação
# ---------------------------------------------------------------------------

def build_train_transform(
    image_size: int = TARGET_SIZE,
    h_flip_prob: float = 0.5,
    rotation_degrees: float = 15.0,
    color_jitter_brightness: float = 0.3,
    color_jitter_contrast: float = 0.3,
    color_jitter_saturation: float = 0.2,
    color_jitter_hue: float = 0.05,
    random_erasing_prob: float = 0.2,
) -> transforms.Compose:
    """Monta o pipeline de transformações com aumento de dados para o treino.

    Aplicamos várias distorções aleatórias para que o modelo veja a mesma
    imagem de ângulos e condições diferentes a cada época — isso evita que
    ele decore os dados de treino (overfitting).

    Ordem das etapas:
      1. Redimensiona para um pouco maior que o alvo, depois recorta aleatoriamente.
      2. Espelhamento horizontal aleatório.
      3. Rotação aleatória.
      4. Variação de brilho, contraste, saturação e tom.
      5. Converte para tensor (pixels de 0-255 viram 0.0-1.0).
      6. Normalização ImageNet.
      7. Apagamento aleatório de um bloco (simula oclusão do rosto).

    Args:
        image_size: Resolução final da imagem (altura = largura).
        h_flip_prob: Probabilidade de espelhar horizontalmente.
        rotation_degrees: Ângulo máximo de rotação.
        color_jitter_brightness: Intensidade da variação de brilho.
        color_jitter_contrast: Intensidade da variação de contraste.
        color_jitter_saturation: Intensidade da variação de saturação.
        color_jitter_hue: Intensidade da variação de tonalidade.
        random_erasing_prob: Probabilidade de apagar um bloco da imagem.

    Returns:
        Pipeline de transformações do torchvision.
    """
    # Redimensiona 10% maior que o alvo, depois recorta aleatoriamente
    # para adicionar variação de posição sem perder o rosto.
    resize_size = int(image_size * 1.1)

    return transforms.Compose(
        [
            transforms.Resize(
                (resize_size, resize_size),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=h_flip_prob),
            transforms.RandomRotation(
                degrees=rotation_degrees,
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(
                brightness=color_jitter_brightness,
                contrast=color_jitter_contrast,
                saturation=color_jitter_saturation,
                hue=color_jitter_hue,
            ),
            transforms.ToTensor(),
            get_normalize_transform(),
            transforms.RandomErasing(p=random_erasing_prob, scale=(0.02, 0.15)),
        ]
    )


def build_val_transform(image_size: int = TARGET_SIZE) -> transforms.Compose:
    """Monta o pipeline determinístico para validação e teste.

    Sem aumento de dados — apenas redimensiona e normaliza.
    Assim a avaliação é sempre igual, tornando as métricas comparáveis.

    Args:
        image_size: Resolução final (altura = largura).

    Returns:
        Pipeline de transformações do torchvision.
    """
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.ToTensor(),
            get_normalize_transform(),
        ]
    )


def build_inference_transform(image_size: int = TARGET_SIZE) -> transforms.Compose:
    """Monta o pipeline para inferência em tempo real (webcam).

    Idêntico ao pipeline de validação — sem aumento de dados.
    O frame do OpenCV precisa ser convertido de BGR para RGB antes de usar.

    Args:
        image_size: Resolução alvo.

    Returns:
        Pipeline de transformações (mesmo que validação).
    """
    return build_val_transform(image_size=image_size)


# ---------------------------------------------------------------------------
# Auxiliares para converter frames do OpenCV em tensores
# ---------------------------------------------------------------------------

def bgr_crop_to_tensor(
    bgr_crop: np.ndarray,
    transform: transforms.Compose,
) -> torch.Tensor:
    """Converte um recorte de rosto do OpenCV (BGR) em tensor normalizado.

    O OpenCV trabalha com imagens em ordem BGR (azul-verde-vermelho), mas
    o PyTorch e o PIL esperam RGB. Esta função faz a conversão e aplica
    o pipeline de transformação.

    Args:
        bgr_crop: Recorte do rosto vindo do OpenCV, forma (H, W, 3) em BGR.
        transform: Pipeline a aplicar (normalmente ``build_inference_transform()``).

    Returns:
        Tensor float de forma (1, C, H, W) pronto para o modelo.
    """
    # Inverte a ordem dos canais: BGR → RGB
    rgb_array = bgr_crop[:, :, ::-1].copy()
    pil_image = Image.fromarray(rgb_array, mode="RGB")
    tensor = transform(pil_image)           # (C, H, W)
    return tensor.unsqueeze(0)              # adiciona dimensão de lote → (1, C, H, W)


def build_transform_from_config(cfg: dict, split: str = "train") -> transforms.Compose:
    """Constrói o pipeline de transformação direto do dicionário de configuração.

    Lê os parâmetros do config.yaml e monta o pipeline correto para a
    divisão solicitada (treino, validação ou teste).

    Args:
        cfg: Dicionário de configuração carregado do config.yaml.
        split: "train", "val" ou "test".

    Returns:
        Pipeline de transformações adequado para o split.
    """
    image_size: int = cfg["ferplus"]["image_size"]

    if split == "train":
        aug = cfg["training"]["augmentation"]
        cj = aug["color_jitter"]
        return build_train_transform(
            image_size=image_size,
            h_flip_prob=aug["random_horizontal_flip"],
            rotation_degrees=float(aug["random_rotation_degrees"]),
            color_jitter_brightness=float(cj["brightness"]),
            color_jitter_contrast=float(cj["contrast"]),
            color_jitter_saturation=float(cj["saturation"]),
            color_jitter_hue=float(cj["hue"]),
            random_erasing_prob=float(aug["random_erasing_prob"]),
        )
    else:
        return build_val_transform(image_size=image_size)
