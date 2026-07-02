"""
trainer.py
----------
Trainer: orquestra os loops de treino e validação, precisão mista (AMP),
callbacks e o registro de métricas no WandB.

Como funciona o fluxo por época:
    1. on_epoch_start → callbacks ajustam fases e otimizador
    2. train_one_epoch → passa por todos os lotes de treino
    3. validate → avalia no conjunto de validação
    4. scheduler.step → ajusta a taxa de aprendizado
    5. on_epoch_end → callbacks salvam checkpoints e decidem se param

Detalhes de implementação:
  - Um Trainer por fold (crie um novo para cada iteração do K-Fold).
  - Precisão mista (FP16) via GradScaler acelera o treino na GPU.
  - Suporta rótulos inteiros (padrão) e rótulos suaves do MixUp.
  - O WandB é opcional; o treino funciona normalmente sem ele.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from training.callbacks import Callback

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cálculo rápido de métricas (versão leve — métricas completas em evaluation/)
# ---------------------------------------------------------------------------

def _accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    """Acurácia: fração de predições corretas."""
    return float((preds == labels).mean())


def _f1_macro(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """F1-macro calculado do zero, sem dependência do sklearn.

    Calcula o F1 para cada classe separadamente e tira a média simples.
    Isso garante que classes raras tenham o mesmo peso que as comuns.
    """
    f1_per_class: List[float] = []
    for c in range(num_classes):
        tp = int(((preds == c) & (labels == c)).sum())   # acertou a classe c
        fp = int(((preds == c) & (labels != c)).sum())   # disse c mas era outra
        fn = int(((preds != c) & (labels == c)).sum())   # era c mas disse outra
        denom_p = tp + fp
        denom_r = tp + fn
        precision = tp / denom_p if denom_p > 0 else 0.0
        recall = tp / denom_r if denom_r > 0 else 0.0
        denom_f = precision + recall
        f1_per_class.append(
            2 * precision * recall / denom_f if denom_f > 0 else 0.0
        )
    return float(np.mean(f1_per_class))


# ---------------------------------------------------------------------------
# Trainer principal
# ---------------------------------------------------------------------------

class Trainer:
    """Orquestrador de treino para um único fold da validação cruzada.

    Args:
        model: EmotionCNN (ou qualquer nn.Module compatível).
        optimizer: Otimizador configurado (Adam, AdamW…).
        loss_fn: Função de perda que aceita (logits, targets); targets podem
                 ser rótulos inteiros ou distribuições suaves do MixUp.
        train_loader: DataLoader do split de treino.
        val_loader: DataLoader do split de validação.
        device: Dispositivo torch onde rodar (CPU ou GPU).
        max_epochs: Número máximo de épocas de treino.
        callbacks: Lista de Callback (a ordem importa).
        scheduler: Agendador de taxa de aprendizado (opcional).
        mixed_precision: Ativa o treinamento FP16 na GPU (padrão True).
        num_classes: Número de emoções (padrão 7).
        wandb_run: Objeto wandb.run ativo, ou None para desabilitar.
        log_interval: Registra a perda de treino a cada N lotes.
        fold_idx: Índice do fold, usado apenas para nomear as métricas no WandB.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        max_epochs: int = 50,
        callbacks: Optional[List[Callback]] = None,
        scheduler: Optional[Any] = None,
        mixed_precision: bool = True,
        num_classes: int = 7,
        wandb_run: Optional[Any] = None,
        log_interval: int = 10,
        fold_idx: int = 0,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.max_epochs = max_epochs
        self.callbacks = callbacks or []
        self.scheduler = scheduler
        self.num_classes = num_classes
        self.wandb_run = wandb_run
        self.log_interval = log_interval
        self.fold_idx = fold_idx

        # O GradScaler gerencia a escala dos gradientes para FP16
        # Na CPU ele não faz nada (é um no-op)
        self.use_amp = mixed_precision and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # Histórico de métricas ao longo das épocas deste fold
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1_macro": [],
        }
        self._best_f1: float = 0.0

    # ------------------------------------------------------------------
    # Estado passado aos callbacks
    # ------------------------------------------------------------------

    def _build_state(self) -> Dict[str, Any]:
        """Monta o dicionário de estado compartilhado com os callbacks."""
        return {
            "model": self.model,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "head_lr": self.optimizer.param_groups[-1]["lr"],
        }

    # ------------------------------------------------------------------
    # Época de treino
    # ------------------------------------------------------------------

    def train_one_epoch(self, epoch: int) -> float:
        """Executa uma passagem completa pelo loader de treino.

        Aceita lotes com rótulos inteiros (padrão) ou rótulos suaves (MixUp).

        Args:
            epoch: Índice da época atual (usado nos logs).

        Returns:
            Perda média de treino sobre todos os lotes.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch[0].to(self.device, non_blocking=True)
            targets = batch[1].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)   # limpa gradientes anteriores

            with autocast(enabled=self.use_amp):
                logits = self.model(images)
                loss = self._compute_loss(logits, targets)

            self.scaler.scale(loss).backward()
            # Limita a norma dos gradientes para estabilizar o treino com FP16
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=1.0
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            n_batches += 1

            if (batch_idx + 1) % self.log_interval == 0:
                avg = total_loss / n_batches
                logger.debug(
                    "Fold %d | Época %d | Lote %d/%d | perda=%.4f",
                    self.fold_idx,
                    epoch,
                    batch_idx + 1,
                    len(self.train_loader),
                    avg,
                )
                if self.wandb_run is not None:
                    self.wandb_run.log(
                        {
                            f"fold{self.fold_idx}/train_loss_step": avg,
                            "epoch": epoch,
                        }
                    )

        return total_loss / max(n_batches, 1)

    def _compute_loss(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Calcula a perda para rótulos inteiros ou suaves (MixUp).

        Args:
            logits: Saída do modelo de forma (B, C).
            targets: Rótulos inteiros (B,) ou distribuições suaves (B, C).

        Returns:
            Tensor escalar com o valor da perda.
        """
        if targets.dim() == 1:
            # Rótulos inteiros — CrossEntropyLoss padrão
            return self.loss_fn(logits, targets)
        else:
            # Rótulos suaves do MixUp — entropia cruzada manual
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            return -(targets * log_probs).sum(dim=-1).mean()

    # ------------------------------------------------------------------
    # Época de validação
    # ------------------------------------------------------------------

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Executa uma passagem completa pelo loader de validação.

        Args:
            epoch: Índice da época atual.

        Returns:
            Dicionário com: val_loss, val_acc, val_f1_macro, val_latency_ms.
        """
        self.model.eval()
        total_loss = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []
        latencies: List[float] = []

        for batch in self.val_loader:
            images = batch[0].to(self.device, non_blocking=True)
            labels = batch[1].to(self.device, non_blocking=True)

            t0 = time.perf_counter()
            with autocast(enabled=self.use_amp):
                logits = self.model(images)
            latencies.append((time.perf_counter() - t0) * 1000)  # converte para ms

            # A validação sempre usa rótulos inteiros (sem MixUp)
            if labels.dim() > 1:
                labels = labels.argmax(dim=1)
            loss = self.loss_fn(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

        preds_arr = np.array(all_preds)
        labels_arr = np.array(all_labels)

        return {
            "val_loss": total_loss / max(len(self.val_loader), 1),
            "val_acc": _accuracy(preds_arr, labels_arr),
            "val_f1_macro": _f1_macro(preds_arr, labels_arr, self.num_classes),
            "val_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        }

    # ------------------------------------------------------------------
    # Loop de treino completo
    # ------------------------------------------------------------------

    def fit(self) -> Dict[str, List[float]]:
        """Executa o loop de treino por até max_epochs épocas.

        Chama todos os hooks dos callbacks e integra com o scheduler de LR.

        Returns:
            self.history: dicionário com listas de métricas por época.
        """
        logger.info(
            "Fold %d — iniciando treino por até %d épocas em %s.",
            self.fold_idx,
            self.max_epochs,
            self.device,
        )

        for epoch in range(self.max_epochs):
            state = self._build_state()

            # Callbacks no início da época (ex: muda de fase)
            for cb in self.callbacks:
                cb.on_epoch_start(epoch, state)

            # Passagem de treino
            t_epoch_start = time.perf_counter()
            train_loss = self.train_one_epoch(epoch)
            train_time = time.perf_counter() - t_epoch_start

            # Passagem de validação
            val_metrics = self.validate(epoch)
            val_loss = val_metrics["val_loss"]
            val_acc = val_metrics["val_acc"]
            val_f1 = val_metrics["val_f1_macro"]
            latency = val_metrics["val_latency_ms"]

            # Atualiza o scheduler (CosineAnnealing ou ReduceLROnPlateau)
            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(val_f1)   # plateau precisa da métrica
                else:
                    self.scheduler.step()

            # Registra no histórico
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1_macro"].append(val_f1)
            if val_f1 > self._best_f1:
                self._best_f1 = val_f1

            # Log no console
            head_lr = self.optimizer.param_groups[-1]["lr"]
            logger.info(
                "Fold %d | Época %03d | "
                "perda_treino=%.4f | perda_val=%.4f | "
                "acc_val=%.4f | f1_val=%.4f | "
                "lr=%.2e | tempo=%.1fs | latência=%.1fms",
                self.fold_idx,
                epoch,
                train_loss,
                val_loss,
                val_acc,
                val_f1,
                head_lr,
                train_time,
                latency,
            )

            # Log no WandB
            if self.wandb_run is not None:
                self._log_wandb(epoch, train_loss, val_metrics, head_lr)

            # Callbacks no fim da época (checkpoint, early stopping…)
            metrics_for_callbacks = {
                "train_loss": train_loss,
                **val_metrics,
            }
            stop = False
            state = self._build_state()   # atualiza após possível reconstrução do otimizador
            for cb in self.callbacks:
                if cb.on_epoch_end(epoch, metrics_for_callbacks, state):
                    stop = True

            if stop:
                logger.info(
                    "Fold %d — treino interrompido antecipadamente na época %d.",
                    self.fold_idx,
                    epoch,
                )
                break

        logger.info(
            "Fold %d — treino concluído. Melhor val_f1_macro=%.4f.",
            self.fold_idx,
            self._best_f1,
        )
        return self.history

    # ------------------------------------------------------------------
    # Registro no WandB
    # ------------------------------------------------------------------

    def _log_wandb(
        self,
        epoch: int,
        train_loss: float,
        val_metrics: Dict[str, float],
        head_lr: float,
    ) -> None:
        """Envia as métricas da época para o Weights & Biases.

        Args:
            epoch: Índice da época.
            train_loss: Perda média de treino.
            val_metrics: Dicionário retornado por validate().
            head_lr: Taxa de aprendizado atual da cabeça.
        """
        prefix = f"fold{self.fold_idx}"
        self.wandb_run.log(
            {
                f"{prefix}/perda_treino": train_loss,
                f"{prefix}/perda_val": val_metrics["val_loss"],
                f"{prefix}/acc_val": val_metrics["val_acc"],
                f"{prefix}/f1_macro_val": val_metrics["val_f1_macro"],
                f"{prefix}/latencia_ms": val_metrics["val_latency_ms"],
                f"{prefix}/lr_cabeca": head_lr,
                "epoch": epoch,
            }
        )

    # ------------------------------------------------------------------
    # Representação
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Trainer("
            f"fold={self.fold_idx}, "
            f"max_epochs={self.max_epochs}, "
            f"device={self.device}, "
            f"amp={self.use_amp})"
        )


# ---------------------------------------------------------------------------
# Fábrica a partir do config.yaml
# ---------------------------------------------------------------------------

def build_trainer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    callbacks: Optional[List[Callback]] = None,
    wandb_run: Optional[Any] = None,
    fold_idx: int = 0,
    override_lr: Optional[float] = None,
    override_dropout1: Optional[float] = None,
    override_dropout2: Optional[float] = None,
) -> Trainer:
    """Constrói um Trainer a partir do dicionário de configuração.

    Monta o otimizador AdamW e o scheduler CosineAnnealingLR com os
    valores do config, com suporte a sobrescritas do Optuna.

    Args:
        model: EmotionCNN pronto para treino (fase já configurada).
        train_loader: DataLoader de treino.
        val_loader: DataLoader de validação.
        cfg: Dicionário carregado do config.yaml.
        callbacks: Lista de callbacks pré-construídos.
        wandb_run: Run ativo do WandB, ou None.
        fold_idx: Índice do fold atual.
        override_lr: Sobrescreve a taxa de aprendizado do config (usado pelo Optuna).
        override_dropout1: Sobrescreve dropout1 (Optuna).
        override_dropout2: Sobrescreve dropout2 (Optuna).

    Returns:
        Instância configurada de Trainer.
    """
    training = cfg["training"]
    puf = training["progressive_unfreezing"]

    lr = override_lr if override_lr is not None else float(training["lr"])
    weight_decay = float(training["weight_decay"])

    # Resolve o dispositivo com fallback para CPU
    device_str = cfg["inference"]["device"]
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    # Na Fase 1 a backbone está congelada, então a taxa dela começa em 0
    param_groups = model.get_parameter_groups(
        head_lr=lr,
        backbone_lr=0.0,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    # CosineAnnealingLR reduz a taxa suavemente de lr até phase3_lr ao longo das épocas
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(training["epochs"]),
        eta_min=float(puf["phase3_lr"]),
    )

    loss_fn = nn.CrossEntropyLoss(
        label_smoothing=float(training.get("label_smoothing", 0.0))
    )

    return Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=int(training["epochs"]),
        callbacks=callbacks or [],
        scheduler=scheduler,
        mixed_precision=bool(training.get("mixed_precision", True)),
        num_classes=int(cfg["model"]["num_classes"]),
        wandb_run=wandb_run,
        log_interval=int(cfg["wandb"].get("log_interval", 10)),
        fold_idx=fold_idx,
    )
