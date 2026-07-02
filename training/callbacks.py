"""
callbacks.py
------------
Callbacks de treinamento usados pelo loop do Trainer.

O que são callbacks?
    São "ganchos" que o Trainer chama em momentos específicos do treino
    — no início e no fim de cada época. Isso permite adicionar comportamentos
    extras sem modificar o loop principal.

Protocolo dos hooks:
    on_epoch_start(epoch, estado_do_trainer) → None
    on_epoch_end(epoch, métricas, estado_do_trainer) → bool  (True = parar)

Callbacks implementados:
    ProgressiveUnfreezing  – muda a fase da EmotionCNN e reconfigura o
                             otimizador quando a época cruza uma fronteira de fase.
    ModelCheckpoint        – salva os pesos do modelo sempre que uma métrica melhora.
    EarlyStopping          – para o treino quando a métrica estagna por N épocas
                             e restaura os melhores pesos.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from models.emotion_cnn import EmotionCNN

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classe base para todos os callbacks
# ---------------------------------------------------------------------------

class Callback:
    """Callback base abstrato. Herde e sobreescreva apenas os hooks necessários."""

    def on_epoch_start(self, epoch: int, state: Dict[str, Any]) -> None:
        """Chamado no início de cada época, antes do loop de treino.

        Args:
            epoch: Índice da época (começa em 0).
            state: Dicionário mutável com model, optimizer, scheduler…
        """

    def on_epoch_end(self, epoch: int, metrics: Dict[str, float], state: Dict[str, Any]) -> bool:
        """Chamado no final de cada época, após a validação.

        Args:
            epoch: Índice da época (começa em 0).
            metrics: Dicionário com os valores das métricas desta época.
            state: Dicionário mutável com o estado do trainer.

        Returns:
            True para sinalizar ao Trainer que deve parar; False para continuar.
        """
        return False


# ---------------------------------------------------------------------------
# Descongelamento progressivo
# ---------------------------------------------------------------------------

class ProgressiveUnfreezing(Callback):
    """Avança a EmotionCNN pelas três fases de descongelamento progressivo.

    Por que isso é importante?
        Se descongelarmos a backbone toda de uma vez com taxa alta, o modelo
        "esquece" tudo que aprendeu no ImageNet. O descongelamento progressivo
        libera as camadas aos poucos, com taxas decrescentes, preservando o
        conhecimento pré-treinado.

    Cronograma (todas as contagens de época começam em 0):
        Fase 1: épocas [0, phase1_epochs)           → só a cabeça
        Fase 2: épocas [phase1_epochs,
                        phase1_epochs+phase2_epochs) → + últimos 2 blocos
        Fase 3: épocas [phase1_epochs+phase2_epochs, …) → backbone completa

    Args:
        phase1_epochs: Épocas com a backbone completamente congelada.
        phase2_epochs: Épocas com apenas os últimos blocos descongelados.
        phase2_lr: Taxa de aprendizado para os blocos recém-liberados na fase 2.
        phase3_lr: Taxa de aprendizado para toda a backbone na fase 3.
        weight_decay: Regularização L2 aplicada a todos os grupos.
        verbose: Registra uma mensagem quando uma fronteira de fase é cruzada.
    """

    def __init__(
        self,
        phase1_epochs: int = 5,
        phase2_epochs: int = 10,
        phase2_lr: float = 1e-4,
        phase3_lr: float = 1e-5,
        weight_decay: float = 1e-4,
        verbose: bool = True,
    ) -> None:
        self.phase1_epochs = phase1_epochs
        self.phase2_epochs = phase2_epochs
        self.phase3_start = phase1_epochs + phase2_epochs
        self.phase2_lr = phase2_lr
        self.phase3_lr = phase3_lr
        self.weight_decay = weight_decay
        self.verbose = verbose
        self._current_phase: int = 0   # 0 = não inicializado ainda

    def _determine_phase(self, epoch: int) -> int:
        """Determina em qual fase estamos com base na época atual."""
        if epoch < self.phase1_epochs:
            return 1
        if epoch < self.phase3_start:
            return 2
        return 3

    def _rebuild_optimizer(
        self,
        model: EmotionCNN,
        optimizer: optim.Optimizer,
        phase: int,
        head_lr: float,
    ) -> None:
        """Reconstrói os grupos de parâmetros do otimizador para a nova fase.

        Substituímos apenas os grupos de parâmetros (e suas taxas), mantendo
        os buffers internos do otimizador (momentum, m/v do Adam…) intactos
        para os parâmetros que já estavam sendo treinados.

        Args:
            model: A EmotionCNN em treino.
            optimizer: Otimizador existente a ser atualizado.
            phase: Nova fase (1, 2 ou 3).
            head_lr: Taxa atual da cabeça (lida antes de reconstruir).
        """
        # Backbone tem taxa 0 na fase 1, taxa menor nas fases 2 e 3
        backbone_lr = {1: 0.0, 2: self.phase2_lr, 3: self.phase3_lr}[phase]

        new_groups = model.get_parameter_groups(
            head_lr=head_lr,
            backbone_lr=backbone_lr,
            weight_decay=self.weight_decay,
        )
        # Substitui os grupos sem criar um novo otimizador
        optimizer.param_groups = new_groups

    def on_epoch_start(self, epoch: int, state: Dict[str, Any]) -> None:
        """Aplica a transição de fase se a época cruzar uma fronteira.

        Args:
            epoch: Índice da época atual.
            state: Deve conter "model" (EmotionCNN) e "optimizer".
        """
        phase = self._determine_phase(epoch)
        if phase == self._current_phase:
            return  # nenhuma fronteira cruzada, nada a fazer

        model: EmotionCNN = state["model"]
        optimizer: optim.Optimizer = state["optimizer"]

        # Lê a taxa atual da cabeça antes de reconstruir os grupos
        head_lr: float = state.get(
            "head_lr", optimizer.param_groups[-1]["lr"]
        )

        model.set_phase(phase)
        self._rebuild_optimizer(model, optimizer, phase, head_lr)
        self._current_phase = phase

        if self.verbose:
            summary = model.phase_summary()
            logger.info(
                "Época %d — Descongelamento progressivo: mudou para Fase %d. %s",
                epoch,
                phase,
                summary,
            )

    def on_epoch_end(self, epoch: int, metrics: Dict[str, float], state: Dict[str, Any]) -> bool:
        return False   # este callback nunca para o treino


# ---------------------------------------------------------------------------
# Checkpoint do modelo
# ---------------------------------------------------------------------------

class ModelCheckpoint(Callback):
    """Salva os pesos do modelo sempre que uma métrica monitorada melhora.

    Args:
        checkpoint_path: Caminho do arquivo .pt onde os pesos serão salvos.
        monitor: Nome da métrica a observar (padrão: "val_f1_macro").
        mode: "max" se maior é melhor, "min" se menor é melhor.
        verbose: Registra uma mensagem a cada salvamento.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        monitor: str = "val_f1_macro",
        mode: str = "max",
        verbose: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.verbose = verbose

        if mode not in ("max", "min"):
            raise ValueError(f"mode deve ser 'max' ou 'min'; recebeu {mode!r}")
        self.mode = mode
        self.best_value: float = float("-inf") if mode == "max" else float("inf")

    def _is_improvement(self, value: float) -> bool:
        """Verifica se o valor atual é melhor que o melhor já visto."""
        if self.mode == "max":
            return value > self.best_value
        return value < self.best_value

    def on_epoch_end(self, epoch: int, metrics: Dict[str, float], state: Dict[str, Any]) -> bool:
        """Salva o checkpoint se a métrica melhorou.

        Args:
            epoch: Índice da época.
            metrics: Dicionário com as métricas desta época.
            state: Deve conter "model" (nn.Module).

        Returns:
            Sempre False — não para o treino por conta própria.
        """
        value = metrics.get(self.monitor)
        if value is None:
            return False

        if self._is_improvement(value):
            self.best_value = value
            model: nn.Module = state["model"]
            torch.save(model.state_dict(), self.checkpoint_path)
            if self.verbose:
                logger.info(
                    "Época %d — ModelCheckpoint: %s melhorou para %.4f → salvo em '%s'",
                    epoch,
                    self.monitor,
                    value,
                    self.checkpoint_path,
                )
        return False

    @property
    def best(self) -> float:
        """Melhor valor da métrica monitorada já registrado."""
        return self.best_value


# ---------------------------------------------------------------------------
# Parada antecipada (Early Stopping)
# ---------------------------------------------------------------------------

class EarlyStopping(Callback):
    """Para o treino quando uma métrica para de melhorar.

    Por que usar isso?
        Treinar por mais épocas do que o necessário desperdiça tempo e pode
        causar overfitting. O early stopping detecta quando o modelo parou
        de aprender e encerra o treino automaticamente.

    Args:
        monitor: Métrica a observar (padrão: "val_f1_macro").
        patience: Quantas épocas sem melhora antes de parar.
        mode: "max" ou "min".
        min_delta: Melhora mínima para contar como progresso real.
        restore_best_weights: Se True, restaura os melhores pesos ao parar.
        checkpoint_path: Caminho do checkpoint salvo pelo ModelCheckpoint.
        verbose: Registra mensagens sobre o contador de paciência.
    """

    def __init__(
        self,
        monitor: str = "val_f1_macro",
        patience: int = 7,
        mode: str = "max",
        min_delta: float = 1e-4,
        restore_best_weights: bool = True,
        checkpoint_path: Optional[str | Path] = None,
        verbose: bool = True,
    ) -> None:
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.verbose = verbose

        if mode not in ("max", "min"):
            raise ValueError(f"mode deve ser 'max' ou 'min'; recebeu {mode!r}")
        self.mode = mode
        self.best_value: float = float("-inf") if mode == "max" else float("inf")
        self.wait: int = 0                      # contador de épocas sem melhora
        self.stopped_epoch: Optional[int] = None

    def _is_improvement(self, value: float) -> bool:
        """Verifica se houve melhora real acima do min_delta."""
        if self.mode == "max":
            return value > self.best_value + self.min_delta
        return value < self.best_value - self.min_delta

    def on_epoch_end(self, epoch: int, metrics: Dict[str, float], state: Dict[str, Any]) -> bool:
        """Incrementa o contador de paciência e sinaliza parada quando esgotado.

        Args:
            epoch: Índice da época.
            metrics: Dicionário com as métricas desta época.
            state: Deve conter "model" quando restore_best_weights=True.

        Returns:
            True para parar o treino, False para continuar.
        """
        value = metrics.get(self.monitor)
        if value is None:
            return False

        if self._is_improvement(value):
            self.best_value = value
            self.wait = 0   # reinicia o contador ao melhorar
        else:
            self.wait += 1
            if self.verbose:
                logger.info(
                    "Época %d — EarlyStopping: sem melhora em %s "
                    "(melhor=%.4f, atual=%.4f). Paciência %d/%d.",
                    epoch,
                    self.monitor,
                    self.best_value,
                    value,
                    self.wait,
                    self.patience,
                )

        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            logger.info(
                "Época %d — EarlyStopping ativado após %d épocas sem melhora. "
                "Melhor %s = %.4f.",
                epoch,
                self.patience,
                self.monitor,
                self.best_value,
            )
            if self.restore_best_weights:
                self._restore(state)
            return True   # sinaliza ao Trainer para parar

        return False

    def _restore(self, state: Dict[str, Any]) -> None:
        """Carrega os melhores pesos do checkpoint de volta ao modelo.

        Args:
            state: Estado do trainer contendo "model".
        """
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            logger.warning(
                "EarlyStopping: restore_best_weights=True mas o checkpoint "
                "não foi encontrado em %s. Pesos não restaurados.",
                self.checkpoint_path,
            )
            return
        model: nn.Module = state["model"]
        model.load_state_dict(
            torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        )
        logger.info(
            "EarlyStopping: melhores pesos restaurados de '%s'.",
            self.checkpoint_path,
        )

    def reset(self) -> None:
        """Reinicia os contadores internos (útil ao reutilizar entre folds)."""
        self.best_value = float("-inf") if self.mode == "max" else float("inf")
        self.wait = 0
        self.stopped_epoch = None


# ---------------------------------------------------------------------------
# Fábrica a partir do config.yaml
# ---------------------------------------------------------------------------

def build_callbacks(
    cfg: dict,
    checkpoint_path: str | Path,
    fold_idx: int = 0,
) -> list:
    """Constrói a lista padrão de callbacks a partir do dicionário de configuração.

    Retorna [ProgressiveUnfreezing, ModelCheckpoint, EarlyStopping].

    Args:
        cfg: Dicionário carregado do config.yaml.
        checkpoint_path: Diretório (ou caminho .pt) para os checkpoints.
        fold_idx: Índice do fold atual, adicionado ao nome do arquivo.

    Returns:
        Lista de instâncias Callback na ordem em que devem ser executados.
    """
    training = cfg["training"]
    puf_cfg = training["progressive_unfreezing"]

    ckpt_path = Path(checkpoint_path)
    if ckpt_path.suffix != ".pt":
        # Se for um diretório, cria um arquivo por fold
        ckpt_path = ckpt_path / f"best_fold{fold_idx}.pt"

    progressive = ProgressiveUnfreezing(
        phase1_epochs=int(puf_cfg["phase1_epochs"]),
        phase2_epochs=int(puf_cfg["phase2_epochs"]),
        phase2_lr=float(puf_cfg["phase2_lr"]),
        phase3_lr=float(puf_cfg["phase3_lr"]),
        weight_decay=float(training["weight_decay"]),
    )

    checkpoint = ModelCheckpoint(
        checkpoint_path=ckpt_path,
        monitor="val_f1_macro",
        mode="max",
    )

    early_stop = EarlyStopping(
        monitor="val_f1_macro",
        patience=int(training["early_stopping_patience"]),
        mode="max",
        restore_best_weights=True,
        checkpoint_path=ckpt_path,
    )

    return [progressive, checkpoint, early_stop]
