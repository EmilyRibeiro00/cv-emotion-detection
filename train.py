"""
train.py
--------
Ponto de entrada para treinar os 3 modelos de detecção de emoções.

Como usar
---------
# Treino completo (3 backbones × 5 folds):
    python train.py

# Busca de hiperparâmetros + parâmetros arquiteturais com Optuna antes:
    python train.py --optuna

# Treinar apenas um backbone específico:
    python train.py --backbone resnet50

# Treinar apenas um fold específico de um backbone:
    python train.py --backbone efficientnet_b0 --fold 0

# Desabilitar WandB:
    python train.py --no-wandb

Fluxo de execução
-----------------
    1. Lê argumentos e carrega config.yaml
    2. Fixa sementes aleatórias
    3. Inicializa WandB
    4. Constrói o FERPlusDataModule
    5. (Opcional) Executa busca Optuna → integra melhores parâmetros
    6. Para cada backbone em backbone_options:
        a. Para cada fold:
           - Constrói EmotionCNN com esse backbone
           - Treina com callbacks (ProgressiveUnfreezing, Checkpoint, EarlyStopping)
           - Avalia no conjunto de validação
        b. Agrega métricas dos folds (média ± desvio)
        c. Avalia o melhor checkpoint no conjunto de TESTE
    7. Imprime tabela resumo: 3 modelos × 5 execuções × métricas
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Parser de argumentos
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina EmotionCNN com 3 backbones em validação cruzada K-Fold."
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--optuna", action="store_true",
        help="Busca de hiperparâmetros e parâmetros arquiteturais com Optuna.",
    )
    parser.add_argument(
        "--backbone", type=str, default=None,
        help="Treina apenas este backbone (ex: resnet50). Padrão: todos os 3.",
    )
    parser.add_argument(
        "--fold", type=int, default=None,
        help="Treina apenas este índice de fold (base 0).",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Reprodutibilidade
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# WandB
# ---------------------------------------------------------------------------

def _init_wandb(cfg: dict, disabled: bool = False):
    try:
        import wandb
    except ImportError:
        logger.warning("wandb não instalado — registro de experimentos desabilitado.")
        return None

    if disabled:
        return None

    wandb_cfg = cfg.get("wandb", {})
    return wandb.init(
        project=wandb_cfg.get("project", "emotion-detection"),
        entity=wandb_cfg.get("entity") or None,
        config={
            "model":    cfg["model"],
            "training": cfg["training"],
            "ferplus":  cfg["ferplus"],
        },
        reinit=True,
    )


# ---------------------------------------------------------------------------
# Avaliação de um DataLoader
# ---------------------------------------------------------------------------

@torch.no_grad()
def _evaluate_loader(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch.nn.functional as F
    from torch.cuda.amp import autocast

    model.eval()
    all_true, all_pred, all_prob = [], [], []

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1]
        if labels.dim() > 1:
            labels = labels.argmax(dim=1)

        with autocast(enabled=use_amp):
            logits = model(images)

        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        all_true.extend(labels.numpy().tolist())
        all_pred.extend(probs.argmax(axis=1).tolist())
        all_prob.append(probs)

    return (
        np.array(all_true),
        np.array(all_pred),
        np.concatenate(all_prob, axis=0),
    )


# ---------------------------------------------------------------------------
# Treino de um backbone com K-Fold
# ---------------------------------------------------------------------------

def _train_backbone(
    backbone: str,
    cfg: dict,
    dm,
    base_ckpt_dir: Path,
    base_logs_dir: Path,
    device: torch.device,
    use_amp: bool,
    wandb_run: Any,
    args: argparse.Namespace,
) -> Tuple[List[Dict], Path]:
    """Treina um backbone com K-Fold e retorna (fold_results, best_ckpt_path).

    Os checkpoints são salvos em checkpoints/{backbone}/ e os gráficos em
    logs/{backbone}/ para manter a saída de cada modelo separada.

    Args:
        backbone:      Nome do backbone a treinar.
        cfg:           Config completo do config.yaml.
        dm:            FERPlusDataModule já construído.
        base_ckpt_dir: Pasta raiz de checkpoints (subpasta criada internamente).
        base_logs_dir: Pasta raiz de logs (subpasta criada internamente).
        device:        Dispositivo PyTorch.
        use_amp:       Se True, usa precisão mista FP16.
        wandb_run:     Run ativo do WandB, ou None.
        args:          Argumentos da linha de comando.

    Returns:
        Tupla (lista de métricas por fold, caminho do melhor checkpoint).
    """
    from evaluation.metrics import evaluate
    from evaluation.plots import (
        figure_to_wandb_image,
        plot_confusion_matrix,
        plot_fold_loss_summary,
        plot_fold_metric_summary,
        plot_loss_curves,
        plot_per_class_f1_bars,
        plot_roc_curves,
    )
    from models.emotion_cnn import build_model
    from training.callbacks import build_callbacks
    from training.trainer import build_trainer

    ckpt_dir = base_ckpt_dir / backbone
    logs_dir = base_logs_dir / backbone
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    num_classes = int(cfg["model"]["num_classes"])
    k_folds = int(cfg["training"]["k_folds"])
    fold_indices = [args.fold] if args.fold is not None else list(range(k_folds))

    fold_results: List[Dict] = []
    all_train_losses: List[List[float]] = []
    all_val_losses: List[List[float]] = []
    best_fold_f1 = -1.0
    best_fold_ckpt = ckpt_dir / "best_fold0.pt"

    for fold_idx in fold_indices:
        logger.info("  [%s] FOLD %d / %d", backbone, fold_idx, k_folds - 1)

        train_loader, val_loader = dm.get_fold(fold_idx)

        model = build_model(cfg, pretrained=args.pretrained, backbone=backbone)
        model = model.to(device)
        logger.info("  %s", model.phase_summary())

        callbacks = build_callbacks(cfg, ckpt_dir, fold_idx=fold_idx)
        ckpt_path = ckpt_dir / f"best_fold{fold_idx}.pt"

        trainer = build_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            callbacks=callbacks,
            wandb_run=wandb_run,
            fold_idx=fold_idx,
        )

        history = trainer.fit()
        all_train_losses.append(history["train_loss"])
        all_val_losses.append(history["val_loss"])

        fig_loss = plot_loss_curves(
            history["train_loss"], history["val_loss"], fold_idx=fold_idx,
            title=f"Loss — {backbone} Fold {fold_idx}",
        )
        fig_loss.savefig(logs_dir / f"loss_fold{fold_idx}.png", dpi=120)

        y_true, y_pred, y_prob = _evaluate_loader(
            model, val_loader, device, num_classes, use_amp
        )
        fold_metrics = evaluate(y_true, y_pred, y_prob)
        fold_results.append(fold_metrics)

        fold_f1 = fold_metrics["f1_macro"]
        logger.info(
            "  [%s] fold %d — acc=%.4f  f1_macro=%.4f",
            backbone, fold_idx, fold_metrics["accuracy"], fold_f1,
        )

        if fold_f1 > best_fold_f1:
            best_fold_f1 = fold_f1
            best_fold_ckpt = ckpt_path

        fig_cm = plot_confusion_matrix(
            fold_metrics["confusion_matrix"], normalize=True,
            title=f"Matriz de Confusão — {backbone} Fold {fold_idx}",
        )
        fig_cm.savefig(logs_dir / f"cm_fold{fold_idx}.png", dpi=120)

        fig_roc = plot_roc_curves(
            y_true, y_prob, title=f"ROC — {backbone} Fold {fold_idx}"
        )
        fig_roc.savefig(logs_dir / f"roc_fold{fold_idx}.png", dpi=120)

        fig_f1 = plot_per_class_f1_bars(fold_metrics["per_class"], fold_idx=fold_idx)
        fig_f1.savefig(logs_dir / f"f1_bars_fold{fold_idx}.png", dpi=120)

        if wandb_run is not None:
            import wandb
            prefix = f"{backbone}/fold{fold_idx}"
            wandb_run.log({
                f"{prefix}/confusion_matrix": figure_to_wandb_image(fig_cm),
                f"{prefix}/roc_curves":       figure_to_wandb_image(fig_roc),
                f"{prefix}/f1_bars":          figure_to_wandb_image(fig_f1),
            })

    # Resumo agregado dos folds deste backbone
    if len(fold_results) > 1:
        from evaluation.metrics import aggregate_fold_metrics, format_aggregate_report
        agg = aggregate_fold_metrics(fold_results)
        logger.info("\n%s", format_aggregate_report(agg))

        fig_summary = plot_fold_loss_summary(
            all_train_losses, all_val_losses,
            title=f"Loss Média ± Desvio — {backbone}",
        )
        fig_summary.savefig(logs_dir / "loss_summary.png", dpi=120)

        fig_metric = plot_fold_metric_summary(agg)
        fig_metric.savefig(logs_dir / "metric_summary.png", dpi=120)

        if wandb_run is not None:
            wandb_run.log({
                f"{backbone}/summary/loss_curves":         figure_to_wandb_image(fig_summary),
                f"{backbone}/summary/metric_distribution": figure_to_wandb_image(fig_metric),
                f"{backbone}/summary/f1_macro_mean":        agg["f1_macro"]["mean"],
                f"{backbone}/summary/f1_macro_std":         agg["f1_macro"]["std"],
            })

    return fold_results, best_fold_ckpt


# ---------------------------------------------------------------------------
# Tabela resumo: 3 modelos × 5 execuções × métricas
# ---------------------------------------------------------------------------

def _print_summary_table(
    all_results: Dict[str, Dict],
    test_results: Dict[str, Dict],
) -> None:
    """Imprime a tabela resumo exigida pelo enunciado.

    Formato:
        Linhas : 3 modelos × 5 execuções (folds) + linha de média por modelo
        Colunas: Precisão, Recall (Sensibilidade), F1, Acurácia (macro)
    """
    W = 100
    print("\n" + "=" * W)
    print("TABELA RESUMO — 3 MODELOS × 5 EXECUÇÕES (validação cruzada K-Fold)")
    print("=" * W)
    header = f"{'Modelo':<26} {'Exec':>4}  {'Precisão':>9}  {'Recall':>9}  {'F1-Score':>9}  {'Acurácia':>9}"
    print(header)
    print("-" * W)

    for backbone, data in all_results.items():
        fold_results = data["fold_results"]
        for fold_idx, m in enumerate(fold_results):
            print(
                f"{backbone:<26} {fold_idx:>4}  "
                f"{m['precision_macro']:>9.4f}  "
                f"{m['recall_macro']:>9.4f}  "
                f"{m['f1_macro']:>9.4f}  "
                f"{m['accuracy']:>9.4f}"
            )

        # Linha de média
        prec  = np.mean([m["precision_macro"] for m in fold_results])
        rec   = np.mean([m["recall_macro"]     for m in fold_results])
        f1    = np.mean([m["f1_macro"]          for m in fold_results])
        acc   = np.mean([m["accuracy"]          for m in fold_results])
        print(
            f"{'  ↳ MÉDIA':<26} {'---':>4}  "
            f"{prec:>9.4f}  {rec:>9.4f}  {f1:>9.4f}  {acc:>9.4f}"
        )
        print("-" * W)

    # Resultado no conjunto de teste
    if test_results:
        print("\nRESULTADOS NO CONJUNTO DE TESTE (melhor fold de cada modelo)")
        print("-" * W)
        print(f"{'Modelo':<26} {'Precisão':>9}  {'Recall':>9}  {'F1-Score':>9}  {'Acurácia':>9}")
        print("-" * W)
        for backbone, tm in test_results.items():
            print(
                f"{backbone:<26} "
                f"{tm['precision_macro']:>9.4f}  "
                f"{tm['recall_macro']:>9.4f}  "
                f"{tm['f1_macro']:>9.4f}  "
                f"{tm['accuracy']:>9.4f}"
            )
    print("=" * W)


# ---------------------------------------------------------------------------
# Função principal
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    seed_everything(int(cfg["training"]["seed"]))

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    logs_dir = Path(cfg["paths"]["logs_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    device_str = cfg["inference"]["device"]
    if device_str == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA não disponível — usando CPU.")
        device_str = "cpu"
    device = torch.device(device_str)
    use_amp = bool(cfg["training"].get("mixed_precision", True)) and device.type == "cuda"
    logger.info("Dispositivo: %s  |  AMP: %s", device, use_amp)

    wandb_run = _init_wandb(cfg, disabled=args.no_wandb)

    from data.datamodule import FERPlusDataModule
    logger.info("Construindo FERPlusDataModule …")
    dm = FERPlusDataModule.from_config(cfg)

    # Busca Optuna (hiperparâmetros + parâmetros arquiteturais)
    if args.optuna:
        from training.optuna_search import best_params_to_config, run_study
        logger.info("Iniciando busca Optuna (%d trials) …", cfg["optuna"]["n_trials"])
        study = run_study(cfg, dm, wandb_run=wandb_run)
        cfg = best_params_to_config(study, cfg)
        logger.info("Melhores parâmetros aplicados: %s", study.best_trial.params)
        dm = FERPlusDataModule.from_config(cfg)

    # Determina quais backbones treinar
    if args.backbone:
        backbone_list = [args.backbone]
    else:
        backbone_list = cfg["model"].get(
            "backbone_options",
            [cfg["model"].get("backbone", "efficientnet_b0")],
        )

    logger.info("Backbones a treinar: %s", backbone_list)

    all_results: Dict[str, Dict] = {}
    test_results: Dict[str, Dict] = {}

    for backbone in backbone_list:
        logger.info("=" * 60)
        logger.info("BACKBONE: %s", backbone.upper())
        logger.info("=" * 60)

        fold_results, best_ckpt = _train_backbone(
            backbone=backbone,
            cfg=cfg,
            dm=dm,
            base_ckpt_dir=ckpt_dir,
            base_logs_dir=logs_dir,
            device=device,
            use_amp=use_amp,
            wandb_run=wandb_run,
            args=args,
        )
        all_results[backbone] = {"fold_results": fold_results, "best_ckpt": best_ckpt}

        # Avaliação no conjunto de TESTE com o melhor checkpoint deste backbone
        logger.info("[%s] Avaliação no conjunto de TESTE (%s)", backbone, best_ckpt.name)
        if best_ckpt.exists():
            from models.emotion_cnn import build_model
            best_model = build_model(cfg, pretrained=False, backbone=backbone)
            best_model.load_state_dict(
                torch.load(best_ckpt, map_location=device, weights_only=True)
            )
            best_model = best_model.to(device).eval()

            test_loader = dm.test_loader()
            y_true_t, y_pred_t, y_prob_t = _evaluate_loader(
                best_model, test_loader, device, int(cfg["model"]["num_classes"]), use_amp
            )
            from evaluation.metrics import evaluate
            tm = evaluate(y_true_t, y_pred_t, y_prob_t)
            test_results[backbone] = tm

            logger.info(
                "[%s] TESTE — acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f",
                backbone, tm["accuracy"], tm["precision_macro"],
                tm["recall_macro"], tm["f1_macro"],
            )

            from evaluation.plots import plot_confusion_matrix, plot_roc_curves
            backbone_logs = logs_dir / backbone
            plot_confusion_matrix(
                tm["confusion_matrix"], normalize=True,
                title=f"Matriz de Confusão — Teste — {backbone}",
            ).savefig(backbone_logs / "cm_test.png", dpi=120)
            plot_roc_curves(
                y_true_t, y_prob_t,
                title=f"ROC — Teste — {backbone}",
            ).savefig(backbone_logs / "roc_test.png", dpi=120)

            if wandb_run is not None:
                wandb_run.log({
                    f"{backbone}/test/accuracy":        tm["accuracy"],
                    f"{backbone}/test/f1_macro":        tm["f1_macro"],
                    f"{backbone}/test/precision_macro": tm["precision_macro"],
                    f"{backbone}/test/recall_macro":    tm["recall_macro"],
                })
        else:
            logger.warning("[%s] Checkpoint não encontrado em %s.", backbone, best_ckpt)

    # Tabela resumo final
    _print_summary_table(all_results, test_results)

    if wandb_run is not None:
        wandb_run.finish()

    logger.info(
        "Treino concluído. Checkpoints em '%s', gráficos em '%s'.",
        ckpt_dir, logs_dir,
    )


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
