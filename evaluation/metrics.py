"""
evaluation/metrics.py
---------------------
Métricas de avaliação completas para a EmotionCNN.

O que cada métrica mede?
    Acurácia    : % de acertos no total (simples, mas pode enganar em datasets
                  desbalanceados — se 90% das imagens são "feliz", acertar
                  sempre "feliz" dá 90% de acurácia sem aprender nada).
    Precisão    : Dos que o modelo disse "feliz", quantos realmente eram?
    Recall      : De todos os "feliz" reais, quantos o modelo encontrou?
    F1-macro    : Média harmônica entre precisão e recall, calculada por
                  classe e depois média simples — ideal para datasets
                  desbalanceados pois trata todas as emoções igualmente.
    Matriz de   : Tabela que mostra as confusões entre classes (qual emoção
    confusão      o modelo confunde com qual).
    AUC-ROC     : Mede a capacidade de separação binária por classe (1 = perfeito,
                  0,5 = aleatório). Funciona mesmo com dados desbalanceados.

Todas as funções aceitam arrays numpy, então funcionam tanto durante o
treino (saída do Trainer) quanto em scripts de análise pós-treino.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from data.dataset import DISPLAY_LABELS, NUM_CLASSES

# Lista de índices de classe usada nas chamadas ao sklearn
_LABELS = list(range(NUM_CLASSES))


# ---------------------------------------------------------------------------
# Métricas escalares (um único número por época)
# ---------------------------------------------------------------------------

def compute_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Acurácia geral: proporção de previsões corretas.

    Args:
        y_true: Rótulos reais como inteiros, forma ``(N,)``.
        y_pred: Rótulos previstos como inteiros, forma ``(N,)``.

    Returns:
        Acurácia entre 0 e 1.
    """
    return float(accuracy_score(y_true, y_pred))


def compute_precision_macro(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Precisão macro: média da precisão de cada emoção.

    "Das vezes que o modelo disse X, quantas vezes estava certo?"
    O "macro" garante que emoções raras pesam igual às comuns.

    Args:
        y_true: Rótulos reais.
        y_pred: Rótulos previstos.

    Returns:
        Precisão macro entre 0 e 1.
    """
    return float(
        precision_score(y_true, y_pred, average="macro", labels=_LABELS, zero_division=0)
    )


def compute_recall_macro(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Recall macro: média do recall de cada emoção.

    "De todos os exemplos reais de X, quantos o modelo encontrou?"
    Recall baixo = o modelo "perde" muitos casos de uma emoção.

    Args:
        y_true: Rótulos reais.
        y_pred: Rótulos previstos.

    Returns:
        Recall macro entre 0 e 1.
    """
    return float(
        recall_score(y_true, y_pred, average="macro", labels=_LABELS, zero_division=0)
    )


def compute_f1_macro(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """F1-score macro: equilíbrio entre precisão e recall.

    Fórmula: F1 = 2 × (precisão × recall) / (precisão + recall).
    É a métrica principal do projeto por ser robusta ao desbalanceamento.

    Args:
        y_true: Rótulos reais.
        y_pred: Rótulos previstos.

    Returns:
        F1-macro entre 0 e 1.
    """
    return float(
        f1_score(y_true, y_pred, average="macro", labels=_LABELS, zero_division=0)
    )


# ---------------------------------------------------------------------------
# Métricas por classe
# ---------------------------------------------------------------------------

def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Precisão, recall e F1 separados para cada uma das 7 emoções.

    Útil para identificar quais emoções o modelo domina e quais ainda
    têm dificuldade (ex.: "medo" costuma ter F1 baixo por ser raro).

    Args:
        y_true: Rótulos reais.
        y_pred: Rótulos previstos.

    Returns:
        Dicionário aninhado: ``{nome_emoção: {"precision": …, "recall": …, "f1": …}}``.
    """
    precisions = precision_score(
        y_true, y_pred, average=None, labels=_LABELS, zero_division=0
    )
    recalls = recall_score(
        y_true, y_pred, average=None, labels=_LABELS, zero_division=0
    )
    f1s = f1_score(
        y_true, y_pred, average=None, labels=_LABELS, zero_division=0
    )

    return {
        DISPLAY_LABELS[i]: {
            "precision": float(precisions[i]),
            "recall":    float(recalls[i]),
            "f1":        float(f1s[i]),
        }
        for i in range(NUM_CLASSES)
    }


# ---------------------------------------------------------------------------
# Matriz de confusão
# ---------------------------------------------------------------------------

def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: bool = False,
) -> np.ndarray:
    """Calcula a matriz de confusão entre as 7 emoções.

    A linha representa a emoção REAL; a coluna representa o que o modelo
    PREVIU. Os erros ficam fora da diagonal principal.
    Normalizar por linha facilita ver a taxa de acerto de cada emoção.

    Args:
        y_true: Rótulos reais.
        y_pred: Rótulos previstos.
        normalize: Se True, cada linha soma 1 (proporção em vez de contagem).

    Returns:
        Array de forma ``(7, 7)`` — inteiro ou float, dependendo de ``normalize``.
    """
    cm = confusion_matrix(y_true, y_pred, labels=_LABELS)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)   # evita divisão por zero
        return cm.astype(np.float64) / row_sums
    return cm


# ---------------------------------------------------------------------------
# AUC-ROC
# ---------------------------------------------------------------------------

def compute_auc_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """AUC-ROC por classe (um-vs-resto) e média macro.

    AUC (Área sob a Curva ROC) mede quão bem o modelo separa cada emoção
    das demais. Valor 1.0 = separação perfeita; 0.5 = aleatório.

    Args:
        y_true: Rótulos reais, forma ``(N,)``.
        y_prob: Probabilidades softmax, forma ``(N, 7)``.

    Returns:
        Dicionário com a chave ``"macro"`` e uma chave por emoção.
        Classes ausentes em ``y_true`` são ignoradas (AUC indefinida).
    """
    # Binariza: para cada classe, cria um vetor 0/1 (pertence ou não pertence)
    y_bin = label_binarize(y_true, classes=_LABELS)   # (N, 7)
    result: Dict[str, float] = {}

    for i, name in enumerate(DISPLAY_LABELS):
        if y_bin[:, i].sum() == 0:
            continue   # classe ausente neste split; AUC indefinida
        try:
            result[name] = float(roc_auc_score(y_bin[:, i], y_prob[:, i]))
        except ValueError:
            pass

    if result:
        try:
            # AUC macro: média sobre todas as classes presentes
            result["macro"] = float(
                roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")
            )
        except ValueError:
            result["macro"] = float(np.mean(list(result.values())))
    else:
        result["macro"] = 0.0

    return result


# ---------------------------------------------------------------------------
# Pacote completo de avaliação
# ---------------------------------------------------------------------------

def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict:
    """Calcula todas as métricas de uma vez e retorna em um único dicionário.

    Chamada conveniente que evita chamar cada função separadamente.

    Args:
        y_true: Rótulos reais, forma ``(N,)``.
        y_pred: Rótulos previstos, forma ``(N,)``.
        y_prob: Probabilidades softmax, forma ``(N, 7)``; necessário para AUC-ROC.

    Returns:
        Dicionário com as chaves:
          - ``"accuracy"``              : float
          - ``"precision_macro"``       : float
          - ``"recall_macro"``          : float
          - ``"f1_macro"``              : float
          - ``"per_class"``             : dict {emoção → {precision, recall, f1}}
          - ``"confusion_matrix"``      : array (7, 7) — contagens brutas
          - ``"confusion_matrix_norm"`` : array (7, 7) — proporções por linha
          - ``"auc_roc"``               : dict (apenas quando y_prob é fornecido)
    """
    result: Dict = {
        "accuracy":              compute_accuracy(y_true, y_pred),
        "precision_macro":       compute_precision_macro(y_true, y_pred),
        "recall_macro":          compute_recall_macro(y_true, y_pred),
        "f1_macro":              compute_f1_macro(y_true, y_pred),
        "per_class":             compute_per_class_metrics(y_true, y_pred),
        "confusion_matrix":      compute_confusion_matrix(y_true, y_pred, normalize=False),
        "confusion_matrix_norm": compute_confusion_matrix(y_true, y_pred, normalize=True),
    }
    if y_prob is not None:
        result["auc_roc"] = compute_auc_roc(y_true, y_prob)
    return result


# ---------------------------------------------------------------------------
# Agregação entre folds
# ---------------------------------------------------------------------------

def aggregate_fold_metrics(
    fold_results: List[Dict],
) -> Dict[str, Dict[str, float]]:
    """Agrega métricas escalares de todos os folds: calcula média e desvio padrão.

    Por que isso é importante?
        Com K-Fold, temos K resultados diferentes para o mesmo modelo.
        A média ± desvio padrão informa tanto o desempenho esperado
        quanto a estabilidade entre os folds.

    Args:
        fold_results: Lista de dicionários, um por fold, cada um da função ``evaluate()``.

    Returns:
        Dicionário: {nome_métrica → {"mean": …, "std": …, "values": […]}}.
    """
    scalar_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    aggregated: Dict[str, Dict[str, float]] = {}

    for key in scalar_keys:
        values = [r[key] for r in fold_results if key in r]
        if not values:
            continue
        arr = np.array(values, dtype=np.float64)
        aggregated[key] = {
            "mean":   float(arr.mean()),
            "std":    float(arr.std()),
            "values": values,
        }

    # F1 por classe: média e desvio entre folds para cada emoção
    per_class_f1: Dict[str, List[float]] = {name: [] for name in DISPLAY_LABELS}
    for r in fold_results:
        for name in DISPLAY_LABELS:
            per_class_f1[name].append(r["per_class"][name]["f1"])

    aggregated["per_class_f1"] = {
        name: {
            "mean":   float(np.mean(vals)),
            "std":    float(np.std(vals)),
            "values": vals,
        }
        for name, vals in per_class_f1.items()
    }

    # AUC-ROC macro: agrega apenas se estiver presente em todos os folds
    auc_values = [
        r["auc_roc"]["macro"]
        for r in fold_results
        if "auc_roc" in r and "macro" in r["auc_roc"]
    ]
    if auc_values:
        arr = np.array(auc_values, dtype=np.float64)
        aggregated["auc_roc_macro"] = {
            "mean":   float(arr.mean()),
            "std":    float(arr.std()),
            "values": auc_values,
        }

    return aggregated


def format_aggregate_report(agg: Dict[str, Dict[str, float]]) -> str:
    """Formata o resumo dos folds como texto legível para o console ou WandB.

    Args:
        agg: Saída de ``aggregate_fold_metrics()``.

    Returns:
        String com múltiplas linhas pronta para imprimir.
    """
    lines = ["=" * 60, "Resumo da Validação Cruzada (K-Fold)", "=" * 60]

    scalar_order = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_roc_macro"]
    for key in scalar_order:
        if key not in agg:
            continue
        entry = agg[key]
        lines.append(f"  {key:<20s}: {entry['mean']:.4f} ± {entry['std']:.4f}")

    lines.append("")
    lines.append("  F1 por classe (média ± desvio entre folds):")
    if "per_class_f1" in agg:
        for name, entry in agg["per_class_f1"].items():
            lines.append(f"    {name:<12s}: {entry['mean']:.4f} ± {entry['std']:.4f}")

    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Acumulador de métricas para inferência lote a lote
# ---------------------------------------------------------------------------

class MetricAccumulator:
    """Acumula previsões de vários lotes e calcula as métricas ao final.

    Por que usar isso?
        Durante a avaliação, o DataLoader entrega os dados em mini-lotes.
        O MetricAccumulator guarda todas as previsões e só chama ``evaluate()``
        uma vez, ao final — garantindo que as métricas sejam corretas.

    Exemplo de uso::

        acc = MetricAccumulator()
        for images, labels in loader:
            logits = model(images)
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)
            acc.update(labels.cpu().numpy(), preds.cpu().numpy(),
                       probs.cpu().numpy())
        metrics = acc.compute()
    """

    def __init__(self) -> None:
        self._y_true: List[int] = []
        self._y_pred: List[int] = []
        self._y_prob: List[np.ndarray] = []

    def update(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> None:
        """Adiciona previsões de um lote ao acumulador.

        Args:
            y_true: Rótulos reais do lote, forma ``(B,)``.
            y_pred: Rótulos previstos do lote, forma ``(B,)``.
            y_prob: Probabilidades softmax do lote, forma ``(B, C)`` (opcional).
        """
        self._y_true.extend(y_true.tolist())
        self._y_pred.extend(y_pred.tolist())
        if y_prob is not None:
            self._y_prob.append(y_prob)

    def compute(self) -> Dict:
        """Calcula todas as métricas sobre os dados acumulados.

        Returns:
            Dicionário como retornado por ``evaluate()``.
        """
        y_true = np.array(self._y_true)
        y_pred = np.array(self._y_pred)
        y_prob = (
            np.concatenate(self._y_prob, axis=0) if self._y_prob else None
        )
        return evaluate(y_true, y_pred, y_prob)

    def reset(self) -> None:
        """Limpa os dados acumulados (útil entre folds ou épocas)."""
        self._y_true.clear()
        self._y_pred.clear()
        self._y_prob.clear()

    def __len__(self) -> int:
        return len(self._y_true)
