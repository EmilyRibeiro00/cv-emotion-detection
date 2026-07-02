"""
inference/pipeline.py
---------------------
EmotionPipeline: orquestrador de inferência ponta a ponta.

Como funciona frame a frame?
    1. O YOLO11n-face detecta todos os rostos → lista de FaceDetection.
    2. Cada recorte de rosto é convertido BGR→RGB→tensor e agrupado em lote.
    3. A EmotionCNN processa o lote inteiro em uma única passagem (FP16 na GPU).
    4. As probabilidades softmax determinam a emoção e a confiança de cada rosto.
    5. Retorna uma lista de EmotionResult com o cronograma detalhado de latência.

Medição de latência por frame:
    - Tempo de detecção (YOLO)          — ms
    - Tempo de classificação (EmotionCNN) — ms
    - Tempo total ponta a ponta          — ms
    - FPS médio rolling sobre uma janela configurável de frames
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data.dataset import DISPLAY_LABELS, NUM_CLASSES
from data.preprocessing import bgr_crop_to_tensor, build_inference_transform
from models.emotion_cnn import EmotionCNN
from models.face_detector import FaceDetection, YOLOFaceDetector


# ---------------------------------------------------------------------------
# Tipos de resultado
# ---------------------------------------------------------------------------

@dataclass
class EmotionResult:
    """Resultado da inferência para um único rosto detectado.

    Atributos:
        detection:     Caixa delimitadora e confiança do YOLO.
        emotion:       Nome da emoção prevista (ex.: ``"happy"``).
        emotion_idx:   Índice da classe entre 0 e 6.
        confidence:    Probabilidade softmax da classe vencedora (0 a 1).
        probabilities: Distribuição completa sobre as 7 emoções, forma ``(7,)``.
    """

    detection: FaceDetection
    emotion: str
    emotion_idx: int
    confidence: float
    probabilities: np.ndarray = field(repr=False)

    def top_k(self, k: int = 3) -> List[Tuple[str, float]]:
        """Retorna as top-k emoções mais prováveis em ordem decrescente.

        Args:
            k: Número de emoções a retornar.

        Returns:
            Lista de tuplas ``(nome_emoção, probabilidade)``.
        """
        indices = np.argsort(self.probabilities)[::-1][:k]
        return [(DISPLAY_LABELS[i], float(self.probabilities[i])) for i in indices]


@dataclass
class FrameMetrics:
    """Estatísticas de tempo e contagem por frame.

    Atributos:
        n_faces:           Número de rostos detectados no frame.
        detection_ms:      Tempo do YOLO em milissegundos.
        classification_ms: Tempo da EmotionCNN em milissegundos.
        total_ms:          Tempo total ponta a ponta em milissegundos.
        fps:               Média rolling de quadros por segundo.
    """

    n_faces: int
    detection_ms: float
    classification_ms: float
    total_ms: float
    fps: float


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

class EmotionPipeline:
    """Pipeline ponta a ponta: detecção de rostos + classificação de emoções.

    Args:
        detector:        Instância de ``YOLOFaceDetector`` já construída.
        classifier:      ``EmotionCNN`` treinada (ou qualquer módulo com saída (B, 7)).
        device:          Dispositivo PyTorch onde a classificação roda.
        half_precision:  Se True e a GPU estiver disponível, usa FP16 (mais rápido).
        image_size:      Resolução esperada pela EmotionCNN (padrão 224).
        fps_window:      Quantos frames recentes usar no cálculo do FPS médio.
        max_faces:       Limite de rostos a classificar por frame (None = sem limite).
    """

    def __init__(
        self,
        detector: YOLOFaceDetector,
        classifier: EmotionCNN,
        device: torch.device,
        half_precision: bool = False,
        image_size: int = 224,
        fps_window: int = 30,
        max_faces: Optional[int] = None,
    ) -> None:
        self.detector = detector
        self.classifier = classifier.to(device).eval()
        self.device = device
        # FP16 só funciona com GPU; ignora o flag se estiver na CPU
        self.half_precision = half_precision and device.type == "cuda"
        self.max_faces = max_faces

        if self.half_precision:
            self.classifier = self.classifier.half()

        # Pipeline de pré-processamento: BGR→RGB→resize→normaliza→tensor
        self._transform = build_inference_transform(image_size=image_size)
        # Deque com tempo de cada frame para calcular FPS médio rolling
        self._frame_times: Deque[float] = deque(maxlen=fps_window)
        self._last_frame_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Ponto de entrada principal
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
    ) -> Tuple[List[EmotionResult], FrameMetrics]:
        """Processa um frame BGR do OpenCV: detecta rostos e classifica emoções.

        Args:
            frame: Array numpy uint8 BGR de forma ``(H, W, 3)``.

        Returns:
            Tupla ``(resultados, métricas)`` onde ``resultados`` é uma lista
            de ``EmotionResult`` (um por rosto) e ``métricas`` contém os
            tempos de cada etapa.
        """
        t_start = time.perf_counter()

        # Etapa 1: detecção de rostos com YOLO
        t_det = time.perf_counter()
        detections = self.detector.detect(frame, max_faces=self.max_faces)
        detection_ms = (time.perf_counter() - t_det) * 1000.0

        results: List[EmotionResult] = []
        classification_ms = 0.0

        if detections:
            # Etapa 2: recorta cada rosto e monta um lote único de tensores
            tensors = self._crops_to_batch(frame, detections)  # (N, C, H, W)

            # Etapa 3: classifica todos os rostos de uma vez (eficiente na GPU)
            t_cls = time.perf_counter()
            probs_batch = self._classify_batch(tensors)         # (N, 7) float32
            classification_ms = (time.perf_counter() - t_cls) * 1000.0

            # Etapa 4: monta os objetos de resultado
            for det, probs in zip(detections, probs_batch):
                idx = int(np.argmax(probs))
                results.append(
                    EmotionResult(
                        detection=det,
                        emotion=DISPLAY_LABELS[idx],
                        emotion_idx=idx,
                        confidence=float(probs[idx]),
                        probabilities=probs,
                    )
                )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        fps = self._update_fps(t_start)

        metrics = FrameMetrics(
            n_faces=len(detections),
            detection_ms=detection_ms,
            classification_ms=classification_ms,
            total_ms=total_ms,
            fps=fps,
        )
        return results, metrics

    # ------------------------------------------------------------------
    # Funções auxiliares internas
    # ------------------------------------------------------------------

    def _crops_to_batch(
        self,
        frame: np.ndarray,
        detections: List[FaceDetection],
    ) -> torch.Tensor:
        """Recorta os rostos do frame e os empilha em um único tensor de lote.

        Args:
            frame: Frame BGR completo.
            detections: Lista de detecções para recortar.

        Returns:
            Tensor float de forma ``(N, 3, H, W)`` no dispositivo ``self.device``.
        """
        tensors = []
        for det in detections:
            crop = det.crop(frame)
            if crop.size == 0:
                # Usa um recorte em branco em vez de travar se a detecção for inválida
                crop = np.zeros((64, 64, 3), dtype=np.uint8)
            t = bgr_crop_to_tensor(crop, self._transform)  # (1, C, H, W)
            tensors.append(t)

        batch = torch.cat(tensors, dim=0).to(self.device, non_blocking=True)

        if self.half_precision:
            batch = batch.half()   # converte para FP16 para inferência mais rápida na GPU

        return batch

    @torch.no_grad()
    def _classify_batch(self, batch: torch.Tensor) -> np.ndarray:
        """Classifica um lote de recortes de rosto e retorna probabilidades softmax.

        O ``@torch.no_grad()`` desativa o cálculo de gradientes, economizando
        memória e acelerando a inferência.

        Args:
            batch: Tensor float (ou half) de forma ``(N, 3, H, W)``.

        Returns:
            Array numpy float32 de forma ``(N, 7)`` — probabilidades softmax.
        """
        logits = self.classifier(batch)             # (N, 7)
        probs = F.softmax(logits.float(), dim=-1)   # sempre float32 na saída
        return probs.cpu().numpy()

    def _update_fps(self, frame_start: float) -> float:
        """Atualiza o contador rolling de FPS e retorna o valor atual.

        Args:
            frame_start: Timestamp do início do frame (``time.perf_counter()``).

        Returns:
            FPS médio atual sobre a janela configurada.
        """
        now = time.perf_counter()
        self._frame_times.append(now - frame_start)

        if len(self._frame_times) < 2:
            return 0.0   # aguarda ao menos dois frames para calcular

        total_time = sum(self._frame_times)
        return len(self._frame_times) / total_time if total_time > 0 else 0.0

    # ------------------------------------------------------------------
    # Aquecimento (warm-up)
    # ------------------------------------------------------------------

    def warmup(self, n_iterations: int = 3) -> None:
        """Executa passagens fictícias para inicializar os kernels CUDA.

        Sem aquecimento, o primeiro frame real sofre um grande pico de latência
        enquanto o CUDA compila e aloca recursos. Esta função elimina esse pico.

        Args:
            n_iterations: Quantos frames fictícios processar.
        """
        # Aquece o detector YOLO
        self.detector.warmup()

        # Aquece a EmotionCNN com um tensor de zeros
        for _ in range(n_iterations):
            dummy_tensor = torch.zeros(
                1, 3, 224, 224,
                dtype=torch.float16 if self.half_precision else torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                _ = self.classifier(dummy_tensor)

    # ------------------------------------------------------------------
    # Representação
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"EmotionPipeline("
            f"device={self.device}, "
            f"half={self.half_precision}, "
            f"detector={self.detector!r})"
        )


# ---------------------------------------------------------------------------
# Fábrica a partir do config.yaml
# ---------------------------------------------------------------------------

def build_pipeline(
    cfg: dict,
    checkpoint_path: str | Path,
) -> EmotionPipeline:
    """Monta um ``EmotionPipeline`` completo a partir do config e de um checkpoint.

    Carrega os pesos do EmotionCNN, constrói o YOLOFaceDetector e retorna
    o pipeline pronto para processar frames.

    Args:
        cfg: Configuração completa do config.yaml.
        checkpoint_path: Caminho para um arquivo ``.pt`` salvo pelo ModelCheckpoint.

    Returns:
        ``EmotionPipeline`` com pesos carregados e modelo em modo de avaliação.

    Raises:
        FileNotFoundError: Se o checkpoint não existir no caminho indicado.
    """
    from models.face_detector import build_face_detector
    from models.emotion_cnn import build_model

    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt}")

    inf_cfg = cfg["inference"]
    device_str = inf_cfg["device"]
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    # Carrega o classificador com os pesos treinados
    classifier = build_model(cfg, pretrained=False)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    classifier.load_state_dict(state)
    classifier.eval()

    # Constrói o detector de rostos
    detector = build_face_detector(cfg)

    pipeline = EmotionPipeline(
        detector=detector,
        classifier=classifier,
        device=device,
        half_precision=bool(inf_cfg.get("half_precision", False)),
        image_size=int(cfg["ferplus"]["image_size"]),
        fps_window=int(inf_cfg.get("target_fps", 30)),
    )
    return pipeline
