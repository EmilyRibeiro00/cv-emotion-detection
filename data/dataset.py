"""
dataset.py
----------
FERPlusDataset: Dataset PyTorch para o conjunto de dados FERPlus.

O FERPlus é uma versão melhorada do FER2013. Em vez de um único anotador
escolhendo a emoção de cada imagem, 10 pessoas votaram independentemente.
Cada linha do CSV contém a contagem de votos para 10 categorias:
  neutral, happiness, surprise, sadness, anger, disgust, fear,
  contempt, unknown, NF (not a face).

Nós usamos apenas 7 dessas categorias (descartamos contempt, unknown e NF)
e determinamos o rótulo final pela maioria dos votos.

Estrutura esperada em disco (uma pasta por divisão):
    <dataset_root>/
      FER2013Train/
        label.csv          # colunas: Image name, neutral, happiness, …, NF
        fer0000000.png
        fer0000001.png
        …
      FER2013Valid/
        label.csv
        *.png
      FER2013Test/
        label.csv
        *.png
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from data.preprocessing import (
    array_to_pil_rgb,
    gray_pixel_string_to_array,
    pil_to_rgb,
)

# ---------------------------------------------------------------------------
# Mapeamento de colunas do CSV para índices de classe (0 a 6)
# ---------------------------------------------------------------------------

# Colunas do CSV que correspondem às 7 emoções que vamos classificar
EMOTION_COLUMNS: List[str] = [
    "neutral",      # 0
    "happiness",    # 1  (exibido como "happy")
    "surprise",     # 2
    "sadness",      # 3  (exibido como "sad")
    "anger",        # 4  (exibido como "angry")
    "disgust",      # 5
    "fear",         # 6
]

# Nomes legíveis exibidos na tela e nos gráficos
DISPLAY_LABELS: List[str] = [
    "neutral",
    "happy",
    "surprise",
    "sad",
    "angry",
    "disgust",
    "fear",
]

# Todas as colunas de voto do CSV (incluindo as que descartamos)
ALL_VOTE_COLUMNS: List[str] = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear", "contempt", "unknown", "NF",
]

NUM_CLASSES: int = len(EMOTION_COLUMNS)


# ---------------------------------------------------------------------------
# Funções para determinar o rótulo a partir dos votos
# ---------------------------------------------------------------------------

def resolve_majority_label(
    vote_row: pd.Series,
    min_votes: int = 1,
) -> int:
    """Retorna o índice da emoção com mais votos (maioria simples).

    Considera apenas as 7 emoções alvo; ignora contempt, unknown e NF.
    Retorna -1 se a amostra não tiver votos suficientes (deve ser descartada).

    Args:
        vote_row: Uma linha do CSV com as contagens de votos.
        min_votes: Mínimo de votos válidos para manter a amostra.

    Returns:
        Índice de classe de 0 a 6, ou -1 para descartar.
    """
    kept_votes = vote_row[EMOTION_COLUMNS]
    total_kept = kept_votes.sum()
    if total_kept < min_votes:
        return -1
    return int(kept_votes.values.argmax())


def resolve_probability_label(
    vote_row: pd.Series,
    min_votes: int = 1,
) -> Tuple[int, np.ndarray]:
    """Retorna o rótulo majoritário E as probabilidades suaves (soft labels).

    As probabilidades suaves representam a "opinião" do grupo de anotadores
    e podem ser usadas para treinar o modelo de forma mais flexível.
    Por exemplo: 6 votos "feliz" e 4 votos "surpresa" viram [0.6, 0.4, ...].

    Args:
        vote_row: Uma linha do CSV com as contagens de votos.
        min_votes: Mínimo de votos válidos para manter a amostra.

    Returns:
        Tupla (rótulo_inteiro, array_de_probabilidades de forma (7,)).
        rótulo é -1 se a amostra deve ser descartada.
    """
    kept_votes = vote_row[EMOTION_COLUMNS].values.astype(np.float32)
    total_kept = kept_votes.sum()
    if total_kept < min_votes:
        return -1, np.zeros(NUM_CLASSES, dtype=np.float32)
    soft_probs = kept_votes / total_kept   # normaliza os votos para somar 1
    hard_label = int(kept_votes.argmax())
    return hard_label, soft_probs


# ---------------------------------------------------------------------------
# Dataset principal
# ---------------------------------------------------------------------------

class FERPlusDataset(Dataset):
    """Dataset PyTorch que lê o CSV do FERPlus e carrega as imagens PNG.

    Suporta dois modos de rótulo:
      - "majority": rótulo inteiro único (emoção com mais votos).
      - "probability": retorna também o vetor de probabilidades suaves (7,).

    Args:
        csv_path: Caminho para o label.csv desta divisão.
        image_dir: Pasta com os arquivos PNG referenciados no CSV.
        transform: Transformações do torchvision aplicadas em cada imagem.
        voting_scheme: "majority" ou "probability".
        min_votes: Mínimo de votos válidos; amostras abaixo são filtradas.
        pixel_col: Se o CSV tiver uma coluna "pixels" (formato FER2013 original),
                   as imagens são decodificadas dela em vez do disco.
    """

    def __init__(
        self,
        csv_path: str | Path,
        image_dir: str | Path,
        transform: Optional[Callable] = None,
        voting_scheme: str = "majority",
        min_votes: int = 1,
        pixel_col: Optional[str] = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.voting_scheme = voting_scheme
        self.min_votes = min_votes
        self.pixel_col = pixel_col

        df = pd.read_csv(csv_path)
        df = self._normalise_columns(df)
        self.samples: List[Dict] = self._build_sample_list(df)

    # ------------------------------------------------------------------
    # Métodos internos
    # ------------------------------------------------------------------

    def _normalise_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Padroniza os nomes das colunas e garante que todas as colunas de voto existam."""
        df.columns = [c.strip() for c in df.columns]
        # Renomeia variantes comuns do nome da coluna de imagem
        rename_map = {
            "Image name": "image_name",
            "image name": "image_name",
            "filename": "image_name",
        }
        df = df.rename(columns=rename_map)
        # Cria colunas de voto faltantes com valor 0
        for col in ALL_VOTE_COLUMNS:
            if col not in df.columns:
                df[col] = 0
        return df

    def _build_sample_list(self, df: pd.DataFrame) -> List[Dict]:
        """Percorre o DataFrame e constrói a lista de amostras válidas."""
        samples: List[Dict] = []
        for _, row in df.iterrows():
            if self.voting_scheme == "probability":
                label, soft_probs = resolve_probability_label(row, self.min_votes)
            else:
                label = resolve_majority_label(row, self.min_votes)
                soft_probs = None

            if label == -1:
                continue  # descarta amostras sem consenso claro

            sample: Dict = {
                "image_name": str(row["image_name"]),
                "label": label,
                "soft_probs": soft_probs,
            }
            if self.pixel_col and self.pixel_col in df.columns:
                sample["pixels"] = str(row[self.pixel_col])
            samples.append(sample)
        return samples

    def _load_image(self, sample: Dict) -> Image.Image:
        """Carrega e retorna a imagem RGB para a amostra indicada."""
        if "pixels" in sample:
            # Decodifica os pixels diretamente da string do CSV (formato FER2013)
            gray_array = gray_pixel_string_to_array(sample["pixels"])
            return array_to_pil_rgb(gray_array)
        img_path = self.image_dir / sample["image_name"]
        image = Image.open(img_path)
        return pil_to_rgb(image)

    # ------------------------------------------------------------------
    # Interface do Dataset PyTorch
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Retorna o número total de amostras no dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple:
        """Retorna uma amostra pelo índice.

        Args:
            idx: Índice da amostra.

        Returns:
            Se voting_scheme == "majority":
                (tensor_imagem, rótulo_inteiro)
            Se voting_scheme == "probability":
                (tensor_imagem, rótulo_inteiro, tensor_probabilidades)
        """
        sample = self.samples[idx]
        image = self._load_image(sample)

        if self.transform is not None:
            image = self.transform(image)

        label = sample["label"]

        if self.voting_scheme == "probability" and sample["soft_probs"] is not None:
            soft_probs = torch.from_numpy(sample["soft_probs"])
            return image, label, soft_probs

        return image, label

    # ------------------------------------------------------------------
    # Métodos utilitários
    # ------------------------------------------------------------------

    def get_labels(self) -> List[int]:
        """Retorna a lista de todos os rótulos inteiros na ordem das amostras.

        Usado pelo WeightedRandomSampler e pela divisão estratificada.
        """
        return [s["label"] for s in self.samples]

    def get_class_weights(self) -> torch.Tensor:
        """Calcula pesos inversamente proporcionais à frequência de cada classe.

        Classes com poucas amostras recebem peso maior, fazendo o sampler
        compensar o desequilíbrio entre as emoções.

        Returns:
            Tensor float de forma (N,) — um peso por amostra.
        """
        labels = np.array(self.get_labels())
        class_counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float32)
        class_counts = np.where(class_counts == 0, 1.0, class_counts)
        class_weights = 1.0 / class_counts   # emoções raras recebem peso maior
        sample_weights = class_weights[labels]
        return torch.from_numpy(sample_weights)

    def class_distribution(self) -> Dict[str, int]:
        """Retorna um dicionário com a contagem de amostras por emoção.

        Útil para verificar o balanceamento do dataset antes de treinar.
        """
        labels = np.array(self.get_labels())
        counts = np.bincount(labels, minlength=NUM_CLASSES)
        return {DISPLAY_LABELS[i]: int(counts[i]) for i in range(NUM_CLASSES)}

    def __repr__(self) -> str:
        dist = self.class_distribution()
        dist_str = ", ".join(f"{k}={v}" for k, v in dist.items())
        return (
            f"FERPlusDataset("
            f"n={len(self)}, "
            f"scheme={self.voting_scheme}, "
            f"distribution=[{dist_str}])"
        )


# ---------------------------------------------------------------------------
# Função de collate com MixUp
# ---------------------------------------------------------------------------

def mixup_collate_fn(
    batch: List[Tuple],
    alpha: float = 0.2,
    num_classes: int = NUM_CLASSES,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Função de collate que aplica MixUp ao montar cada lote.

    MixUp é uma técnica de aumento de dados que mistura duas imagens e
    seus rótulos linearmente. Isso força o modelo a aprender transições
    suaves entre emoções, tornando-o mais robusto.

    Exemplo: imagem_misturada = 0.7 * imagem_A + 0.3 * imagem_B
             rótulo_misto    = 0.7 * rótulo_A + 0.3 * rótulo_B

    Args:
        batch: Lista de tuplas (imagem, rótulo) do FERPlusDataset.
        alpha: Parâmetro da distribuição Beta. alpha=0 desativa o MixUp.
        num_classes: Número de classes de emoção.

    Returns:
        Tupla (imagens_misturadas, rótulos_misturados) como tensores.
    """
    images, labels = zip(*[(b[0], b[1]) for b in batch])
    images = torch.stack(images)                              # (B, C, H, W)

    # Converte rótulos para one-hot (ex: classe 2 → [0, 0, 1, 0, 0, 0, 0])
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    one_hot = torch.zeros(len(labels), num_classes)
    one_hot.scatter_(1, labels_tensor.unsqueeze(1), 1.0)

    if alpha <= 0.0:
        return images, one_hot

    # Sorteia o peso de mistura a partir da distribuição Beta
    lam = float(np.random.beta(alpha, alpha))
    batch_size = images.size(0)
    rand_idx = torch.randperm(batch_size)   # embaralha para criar pares

    mixed_images = lam * images + (1.0 - lam) * images[rand_idx]
    mixed_labels = lam * one_hot + (1.0 - lam) * one_hot[rand_idx]

    return mixed_images, mixed_labels


def build_collate_fn(
    mixup_alpha: float = 0.0,
    num_classes: int = NUM_CLASSES,
) -> Optional[Callable]:
    """Retorna a função de collate adequada com base no alpha do MixUp.

    Se alpha for 0, retorna None e o PyTorch usa seu collate padrão.

    Args:
        mixup_alpha: Parâmetro Beta. 0 = sem MixUp.
        num_classes: Número de classes para o one-hot encoding.

    Returns:
        Função de collate customizada, ou None para usar o padrão.
    """
    if mixup_alpha <= 0.0:
        return None  # usa o collate padrão do PyTorch

    def _fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor]:
        return mixup_collate_fn(batch, alpha=mixup_alpha, num_classes=num_classes)

    return _fn
