"""
optuna_search.py
----------------
Busca automática de hiperparâmetros E parâmetros arquiteturais usando Optuna.

Seguindo o conceito da AnyNet, o Optuna não pesquisa apenas hiperparâmetros
de treino (lr, dropout, weight_decay, batch_size), mas também parâmetros
arquiteturais que definem a capacidade da cabeça classificadora:

  Hiperparâmetros de treino:
    - learning_rate  : escala logarítmica em [lr_min, lr_max]
    - dropout1       : uniforme em [dropout1_min, dropout1_max]
    - dropout2       : uniforme em [dropout2_min, dropout2_max]
    - weight_decay   : escala logarítmica em [weight_decay_min, weight_decay_max]
    - batch_size     : uma das opções em batch_size_choices

  Parâmetros arquiteturais (AnyNet concept):
    - hidden_dim     : capacidade da camada oculta da cabeça (256 / 512 / 1 024)

Cada trial:
    1. Cria um EmotionCNN com a arquitetura sugerida.
    2. Treina apenas no fold 0 (para economizar tempo).
    3. Reporta o F1-macro de validação após cada época (para poda precoce).
    4. Retorna o melhor F1-macro visto durante o trial.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import optuna
import torch
import torch.nn as nn

from data.datamodule import FERPlusDataModule
from models.emotion_cnn import EmotionCNN
from training.callbacks import ProgressiveUnfreezing

logger = logging.getLogger(__name__)

_OPTUNA_FOLD: int = 0


# ---------------------------------------------------------------------------
# Função objetivo
# ---------------------------------------------------------------------------

def objective(
    trial: optuna.Trial,
    cfg: dict,
    datamodule: FERPlusDataModule,
    wandb_run: Optional[Any] = None,
) -> float:
    """Avalia uma combinação de hiperparâmetros + parâmetros arquiteturais.

    O Optuna chama esta função repetidamente. A novidade em relação a uma
    busca comum é a inclusão de hidden_dim como parâmetro arquitetural,
    seguindo o espírito da AnyNet de pesquisar o espaço de design da rede.

    Args:
        trial:      Objeto do Optuna que sugere os valores.
        cfg:        Configuração completa do config.yaml.
        datamodule: DataModule já construído (reutilizamos os splits K-Fold).
        wandb_run:  Run do WandB para registrar métricas por trial (opcional).

    Returns:
        Melhor F1-macro de validação alcançado neste trial.
    """
    ss = cfg["optuna"]["search_space"]
    training = cfg["training"]
    puf = training["progressive_unfreezing"]

    # --- Hiperparâmetros de treino ---
    lr = trial.suggest_float(
        "lr",
        float(ss["lr_min"]),
        float(ss["lr_max"]),
        log=True,
    )
    dropout1 = trial.suggest_float(
        "dropout1",
        float(ss["dropout1_min"]),
        float(ss["dropout1_max"]),
    )
    dropout2 = trial.suggest_float(
        "dropout2",
        float(ss["dropout2_min"]),
        float(ss["dropout2_max"]),
    )
    weight_decay = trial.suggest_float(
        "weight_decay",
        float(ss["weight_decay_min"]),
        float(ss["weight_decay_max"]),
        log=True,
    )
    batch_size = trial.suggest_categorical(
        "batch_size",
        [int(b) for b in ss["batch_size_choices"]],
    )

    # --- Parâmetro arquitetural (AnyNet concept) ---
    # hidden_dim define a capacidade da cabeça classificadora.
    # Pesquisar isso junto com os hiperparâmetros de treino evita ter de
    # fixar um valor arbitrário e encontra a configuração ótima de rede.
    hidden_dim = trial.suggest_categorical(
        "hidden_dim",
        [int(h) for h in ss.get("hidden_dim_choices", [256, 512, 1024])],
    )

    logger.info(
        "Trial %d — lr=%.2e d1=%.2f d2=%.2f wd=%.2e bs=%d hdim=%d",
        trial.number, lr, dropout1, dropout2, weight_decay, batch_size, hidden_dim,
    )

    device_str = cfg["inference"]["device"]
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    # Cria o modelo com os parâmetros sugeridos neste trial
    model = EmotionCNN(
        backbone=cfg["model"].get("backbone", "efficientnet_b0"),
        num_classes=int(cfg["model"]["num_classes"]),
        dropout1=dropout1,
        dropout2=dropout2,
        hidden_dim=hidden_dim,
        pretrained=True,
    )
    model.set_phase(1)
    model = model.to(device)

    temp_dm = FERPlusDataModule.from_config(_override_batch_size(cfg, batch_size))
    train_loader, val_loader = temp_dm.get_fold(_OPTUNA_FOLD)

    param_groups = model.get_parameter_groups(
        head_lr=lr,
        backbone_lr=0.0,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    search_epochs = int(puf["phase1_epochs"]) + int(puf["phase2_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=search_epochs,
        eta_min=float(puf["phase3_lr"]),
    )
    loss_fn = nn.CrossEntropyLoss(
        label_smoothing=float(training.get("label_smoothing", 0.0))
    )

    use_amp = bool(training.get("mixed_precision", True)) and device.type == "cuda"
    from torch.cuda.amp import GradScaler, autocast
    scaler = GradScaler(enabled=use_amp)

    puf_cb = ProgressiveUnfreezing(
        phase1_epochs=int(puf["phase1_epochs"]),
        phase2_epochs=int(puf["phase2_epochs"]),
        phase2_lr=float(puf["phase2_lr"]),
        phase3_lr=float(puf["phase3_lr"]),
        weight_decay=weight_decay,
        verbose=False,
    )

    best_f1 = 0.0
    num_classes = int(cfg["model"]["num_classes"])

    for epoch in range(search_epochs):
        state = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
        puf_cb.on_epoch_start(epoch, state)

        model.train()
        for batch in train_loader:
            images = batch[0].to(device, non_blocking=True)
            targets = batch[1].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                logits = model(images)
                loss = _compute_loss(logits, targets, loss_fn)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                images = batch[0].to(device, non_blocking=True)
                labels = batch[1].to(device, non_blocking=True)
                if labels.dim() > 1:
                    labels = labels.argmax(dim=1)
                with autocast(enabled=use_amp):
                    logits = model(images)
                all_preds.extend(logits.argmax(1).cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        import numpy as np
        val_f1 = _f1_macro_np(
            np.array(all_preds), np.array(all_labels), num_classes
        )
        best_f1 = max(best_f1, val_f1)
        scheduler.step()

        trial.report(val_f1, epoch)
        if trial.should_prune():
            logger.info("Trial %d podado na época %d.", trial.number, epoch)
            raise optuna.TrialPruned()

        if wandb_run is not None:
            wandb_run.log({
                f"optuna/trial_{trial.number}/val_f1": val_f1,
                f"optuna/trial_{trial.number}/epoch": epoch,
            })

    logger.info(
        "Trial %d — melhor val_f1=%.4f | hdim=%d",
        trial.number, best_f1, hidden_dim,
    )
    return best_f1


# ---------------------------------------------------------------------------
# Executor do estudo
# ---------------------------------------------------------------------------

def run_study(
    cfg: dict,
    datamodule: FERPlusDataModule,
    wandb_run: Optional[Any] = None,
    additional_callbacks: Optional[list] = None,
) -> optuna.Study:
    """Cria e executa o estudo Optuna (hiperparâmetros + parâmetros arquiteturais).

    Args:
        cfg:                   Configuração completa do config.yaml.
        datamodule:            DataModule já construído.
        wandb_run:             Run do WandB (opcional).
        additional_callbacks:  Callbacks extras do Optuna.

    Returns:
        Objeto ``optuna.Study`` com todos os trials completados.
    """
    optuna_cfg = cfg["optuna"]
    Path("logs").mkdir(parents=True, exist_ok=True)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=3,
        interval_steps=1,
    )
    sampler = optuna.samplers.TPESampler(seed=int(cfg["training"]["seed"]))

    study = optuna.create_study(
        study_name=str(optuna_cfg.get("study_name", "emotion_detection_hp")),
        direction=str(optuna_cfg.get("direction", "maximize")),
        storage=optuna_cfg.get("storage"),
        load_if_exists=True,
        pruner=pruner,
        sampler=sampler,
    )

    def _wrapped(trial: optuna.Trial) -> float:
        return objective(trial, cfg, datamodule, wandb_run)

    study.optimize(
        _wrapped,
        n_trials=int(optuna_cfg.get("n_trials", 30)),
        timeout=optuna_cfg.get("timeout") or None,
        callbacks=additional_callbacks or [],
        gc_after_trial=True,
        show_progress_bar=True,
    )

    best = study.best_trial
    logger.info(
        "Busca Optuna concluída. Melhor trial #%d | val_f1=%.4f | params=%s",
        best.number, best.value, best.params,
    )

    if wandb_run is not None:
        wandb_run.summary["optuna_best_f1"] = best.value
        wandb_run.summary["optuna_best_params"] = best.params
        wandb_run.summary["optuna_n_trials"] = len(study.trials)

    return study


def best_params_to_config(study: optuna.Study, cfg: dict) -> dict:
    """Copia o config e injeta os melhores parâmetros encontrados pelo Optuna.

    Atualiza tanto hiperparâmetros de treino quanto parâmetros arquiteturais
    (hidden_dim), garantindo que o treino final use a configuração ótima.

    Args:
        study: Estudo Optuna concluído.
        cfg:   Config original.

    Returns:
        Novo dicionário de config com os melhores parâmetros aplicados.
    """
    import copy
    best = study.best_trial.params
    updated = copy.deepcopy(cfg)

    # Hiperparâmetros de treino
    if "lr" in best:
        updated["training"]["lr"] = best["lr"]
    if "dropout1" in best:
        updated["model"]["dropout1"] = best["dropout1"]
    if "dropout2" in best:
        updated["model"]["dropout2"] = best["dropout2"]
    if "weight_decay" in best:
        updated["training"]["weight_decay"] = best["weight_decay"]
    if "batch_size" in best:
        updated["training"]["batch_size"] = best["batch_size"]

    # Parâmetro arquitetural
    if "hidden_dim" in best:
        updated["model"]["hidden_dim"] = best["hidden_dim"]

    return updated


# ---------------------------------------------------------------------------
# Auxiliares internos
# ---------------------------------------------------------------------------

def _override_batch_size(cfg: dict, batch_size: int) -> dict:
    import copy
    c = copy.deepcopy(cfg)
    c["training"]["batch_size"] = batch_size
    return c


def _compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: nn.Module,
) -> torch.Tensor:
    if targets.dim() == 1:
        return loss_fn(logits, targets)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    return -(targets * log_probs).sum(dim=-1).mean()


def _f1_macro_np(
    preds: "np.ndarray",
    labels: "np.ndarray",
    num_classes: int,
) -> float:
    import numpy as np
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    return float(np.mean(f1s))
