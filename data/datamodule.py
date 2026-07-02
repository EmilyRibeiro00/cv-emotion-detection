"""
datamodule.py
-------------
FERPlusDataModule: gerencia as divisões K-Fold, os DataLoaders e o
WeightedRandomSampler para corrigir o desequilíbrio entre classes.

Como funciona:
  - Carregamos o dataset de treino completo uma única vez.
  - O StratifiedKFold divide os dados em k grupos mantendo a proporção
    de cada emoção em cada grupo (estratificado = proporcional).
  - O DataLoader de treino de cada fold usa WeightedRandomSampler para
    que emoções raras apareçam com a mesma frequência que as comuns.
  - O CSV de validação oficial do FERPlus é usado para avaliar cada fold.
  - O CSV de teste é reservado para a avaliação final do melhor modelo.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from data.dataset import (
    FERPlusDataset,
    build_collate_fn,
    NUM_CLASSES,
)
from data.preprocessing import build_transform_from_config, build_val_transform


# ---------------------------------------------------------------------------
# Cria o WeightedRandomSampler para compensar o desequilíbrio de classes
# ---------------------------------------------------------------------------

def _make_weighted_sampler(
    dataset: FERPlusDataset,
    indices: List[int],
) -> WeightedRandomSampler:
    """Cria um sampler que dá mais chance às emoções sub-representadas.

    Calcula os pesos a partir da distribuição do SUBSET (não do dataset
    completo), pois cada fold tem sua própria distribuição de classes.

    Args:
        dataset: Dataset completo com o método get_labels() disponível.
        indices: Índices das amostras de treino neste fold.

    Returns:
        WeightedRandomSampler com reposição, cobrindo todos os índices.
    """
    all_labels = np.array(dataset.get_labels())
    subset_labels = all_labels[indices]

    # Conta quantas amostras existem por classe neste fold
    class_counts = np.bincount(subset_labels, minlength=NUM_CLASSES).astype(np.float64)
    class_counts = np.where(class_counts == 0, 1.0, class_counts)
    # Inverte: classes raras recebem peso maior
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[subset_labels]

    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(indices),
        replacement=True,   # permite sortear a mesma amostra mais de uma vez
    )


# ---------------------------------------------------------------------------
# DataModule principal
# ---------------------------------------------------------------------------

class FERPlusDataModule:
    """Gerencia a construção do dataset, divisão K-Fold e criação dos DataLoaders.

    Uso típico::

        dm = FERPlusDataModule.from_config(cfg)
        for fold_idx, (train_loader, val_loader) in enumerate(dm.fold_loaders()):
            # treina um fold …

        test_loader = dm.test_loader()

    Args:
        dataset_root: Pasta raiz com as subpastas FER2013Train/, FER2013Valid/ e FER2013Test/.
        csv_train: Caminho relativo ao CSV de treino (a partir de dataset_root).
        csv_val: Caminho relativo ao CSV de validação.
        csv_test: Caminho relativo ao CSV de teste.
        image_size: Resolução enviada à EfficientNet (padrão 224).
        batch_size: Amostras por mini-lote.
        k_folds: Número de divisões estratificadas.
        num_workers: Processos paralelos de carregamento de dados.
        pin_memory: Mantém dados na RAM paginada para acelerar GPU.
        voting_scheme: "majority" ou "probability".
        min_votes: Mínimo de votos válidos; filtra amostras ambíguas.
        mixup_alpha: Parâmetro Beta do MixUp (0 = desabilitado).
        augmentation_cfg: Dicionário com os parâmetros de augmentação do config.yaml.
        seed: Semente aleatória para reprodutibilidade dos folds.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        csv_train: str,
        csv_val: str,
        csv_test: str,
        image_size: int = 224,
        batch_size: int = 64,
        k_folds: int = 5,
        num_workers: int = 4,
        pin_memory: bool = True,
        voting_scheme: str = "majority",
        min_votes: int = 1,
        mixup_alpha: float = 0.2,
        augmentation_cfg: Optional[Dict] = None,
        seed: int = 42,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.batch_size = batch_size
        self.k_folds = k_folds
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.mixup_alpha = mixup_alpha
        self.seed = seed

        # Monta os caminhos completos para os CSVs e pastas de imagens
        self._train_csv = self.dataset_root / csv_train
        self._val_csv = self.dataset_root / csv_val
        self._test_csv = self.dataset_root / csv_test

        self._train_img_dir = self._train_csv.parent
        self._val_img_dir = self._val_csv.parent
        self._test_img_dir = self._test_csv.parent

        # Constrói os pipelines de transformação com ou sem configuração personalizada
        if augmentation_cfg is not None:
            cj = augmentation_cfg.get("color_jitter", {})
            from data.preprocessing import build_train_transform
            self._train_transform = build_train_transform(
                image_size=image_size,
                h_flip_prob=float(augmentation_cfg.get("random_horizontal_flip", 0.5)),
                rotation_degrees=float(augmentation_cfg.get("random_rotation_degrees", 15)),
                color_jitter_brightness=float(cj.get("brightness", 0.3)),
                color_jitter_contrast=float(cj.get("contrast", 0.3)),
                color_jitter_saturation=float(cj.get("saturation", 0.2)),
                color_jitter_hue=float(cj.get("hue", 0.05)),
                random_erasing_prob=float(augmentation_cfg.get("random_erasing_prob", 0.2)),
            )
        else:
            from data.preprocessing import build_train_transform
            self._train_transform = build_train_transform(image_size=image_size)

        self._val_transform = build_val_transform(image_size=image_size)

        # Função de collate: aplica MixUp ao montar os lotes (ou usa o padrão)
        self._collate_fn = build_collate_fn(
            mixup_alpha=mixup_alpha,
            num_classes=NUM_CLASSES,
        )

        # Carrega o dataset de treino completo sem transformação ainda
        # (a transformação será injetada por fold no _TransformSubset)
        self._full_train_dataset = FERPlusDataset(
            csv_path=self._train_csv,
            image_dir=self._train_img_dir,
            transform=None,
            voting_scheme=voting_scheme,
            min_votes=min_votes,
        )

        # Calcula os folds estratificados uma única vez
        self._folds: List[Tuple[List[int], List[int]]] = self._compute_folds()

    # ------------------------------------------------------------------
    # Cálculo dos folds
    # ------------------------------------------------------------------

    def _compute_folds(self) -> List[Tuple[List[int], List[int]]]:
        """Executa o StratifiedKFold e retorna pares (índices_treino, índices_val)."""
        labels = np.array(self._full_train_dataset.get_labels())
        skf = StratifiedKFold(
            n_splits=self.k_folds,
            shuffle=True,
            random_state=self.seed,
        )
        return [
            (train_idx.tolist(), val_idx.tolist())
            for train_idx, val_idx in skf.split(np.zeros(len(labels)), labels)
        ]

    # ------------------------------------------------------------------
    # Subset com transformação por divisão
    # ------------------------------------------------------------------

    class _TransformSubset(Subset):
        """Subset que injeta a transformação correta sem duplicar o dataset."""

        def __init__(self, dataset: FERPlusDataset, indices: List[int], transform) -> None:
            super().__init__(dataset, indices)
            self._transform = transform

        def __getitem__(self, idx):
            # Troca temporariamente a transformação, busca o item e restaura
            original_transform = self.dataset.transform
            self.dataset.transform = self._transform
            item = super().__getitem__(idx)
            self.dataset.transform = original_transform
            return item

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def fold_loaders(
        self,
    ) -> Generator[Tuple[DataLoader, DataLoader], None, None]:
        """Gera (train_loader, val_loader) para cada fold estratificado.

        O loader de treino usa WeightedRandomSampler e MixUp (se configurado).
        O loader de validação é determinístico, sem viés de amostragem.

        Yields:
            Tupla (DataLoader_treino, DataLoader_validação).
        """
        for fold_idx, (train_idx, val_idx) in enumerate(self._folds):
            train_subset = self._TransformSubset(
                self._full_train_dataset, train_idx, self._train_transform
            )
            val_subset = self._TransformSubset(
                self._full_train_dataset, val_idx, self._val_transform
            )

            sampler = _make_weighted_sampler(self._full_train_dataset, train_idx)

            train_loader = DataLoader(
                train_subset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=self._collate_fn,
                drop_last=True,          # evita lotes de 1 amostra que quebram o BatchNorm
                persistent_workers=self.num_workers > 0,
            )
            val_loader = DataLoader(
                val_subset,
                batch_size=self.batch_size,
                shuffle=False,           # validação sempre na mesma ordem
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=False,
                persistent_workers=self.num_workers > 0,
            )

            yield train_loader, val_loader

    def get_fold(self, fold_idx: int) -> Tuple[DataLoader, DataLoader]:
        """Retorna (train_loader, val_loader) para um único fold pelo índice.

        Args:
            fold_idx: Inteiro entre 0 e k_folds-1.

        Returns:
            Tupla (DataLoader_treino, DataLoader_validação).
        """
        if not (0 <= fold_idx < self.k_folds):
            raise IndexError(
                f"fold_idx {fold_idx} fora do intervalo para k_folds={self.k_folds}"
            )
        gen = self.fold_loaders()
        for i, loaders in enumerate(gen):
            if i == fold_idx:
                return loaders
        raise RuntimeError("Inalcançável")  # pragma: no cover

    def val_loader(self) -> DataLoader:
        """DataLoader para o split de validação oficial do FERPlus.

        Usado nos trials do Optuna e nos relatórios de validação cruzada.

        Returns:
            DataLoader determinístico sobre FER2013Valid.
        """
        val_dataset = FERPlusDataset(
            csv_path=self._val_csv,
            image_dir=self._val_img_dir,
            transform=self._val_transform,
        )
        return DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
        )

    def test_loader(self) -> DataLoader:
        """DataLoader para o split de teste oficial do FERPlus.

        Reservado para a avaliação final após todo o treino estar completo.

        Returns:
            DataLoader determinístico sobre FER2013Test.
        """
        test_dataset = FERPlusDataset(
            csv_path=self._test_csv,
            image_dir=self._test_img_dir,
            transform=self._val_transform,
        )
        return DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
        )

    def num_training_samples(self, fold_idx: int = 0) -> int:
        """Retorna o número de amostras de treino no fold indicado.

        Args:
            fold_idx: Índice do fold.

        Returns:
            Número de amostras de treino.
        """
        return len(self._folds[fold_idx][0])

    def class_distribution_summary(self) -> Dict[str, Dict[str, int]]:
        """Retorna a distribuição de classes por fold para verificação de balanceamento.

        Returns:
            Dicionário aninhado: {fold_i: {"train": {...}, "val": {...}}}.
        """
        all_labels = np.array(self._full_train_dataset.get_labels())
        from data.dataset import DISPLAY_LABELS
        summary: Dict[str, Dict] = {}
        for i, (train_idx, val_idx) in enumerate(self._folds):
            t_counts = np.bincount(all_labels[train_idx], minlength=NUM_CLASSES)
            v_counts = np.bincount(all_labels[val_idx], minlength=NUM_CLASSES)
            summary[f"fold_{i}"] = {
                "train": {DISPLAY_LABELS[j]: int(t_counts[j]) for j in range(NUM_CLASSES)},
                "val": {DISPLAY_LABELS[j]: int(v_counts[j]) for j in range(NUM_CLASSES)},
            }
        return summary

    # ------------------------------------------------------------------
    # Fábrica a partir do config.yaml
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict) -> "FERPlusDataModule":
        """Constrói um FERPlusDataModule a partir do dicionário de configuração.

        Args:
            cfg: Dicionário carregado do config.yaml via yaml.safe_load.

        Returns:
            Instância configurada de FERPlusDataModule.
        """
        paths = cfg["paths"]
        ferplus = cfg["ferplus"]
        training = cfg["training"]

        return cls(
            dataset_root=paths["dataset_root"],
            csv_train=ferplus["csv_train"],
            csv_val=ferplus["csv_val"],
            csv_test=ferplus["csv_test"],
            image_size=ferplus["image_size"],
            batch_size=training["batch_size"],
            k_folds=training["k_folds"],
            num_workers=training["num_workers"],
            pin_memory=training["pin_memory"],
            voting_scheme=ferplus["voting_scheme"],
            min_votes=ferplus["min_votes"],
            mixup_alpha=float(training["augmentation"].get("mixup_alpha", 0.0)),
            augmentation_cfg=training["augmentation"],
            seed=training["seed"],
        )
