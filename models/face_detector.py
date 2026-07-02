"""
face_detector.py
----------------
Detector de rostos em tempo real usando o YOLO11n-face.

O que este arquivo faz:
  - Carrega o modelo YOLO11n-face via Ultralytics
  - Processa frames do OpenCV e detecta todos os rostos
  - Aplica limiares de confiança e IoU para filtrar detecções ruins
  - Adiciona uma margem ao redor de cada rosto detectado
  - Retorna uma lista limpa de objetos FaceDetection

O detector é sem estado entre chamadas — todo estado fica no objeto YOLO.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

# Biblioteca Ultralytics — instale com: pip install ultralytics
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Tipo de resultado: uma detecção de rosto
# ---------------------------------------------------------------------------

@dataclass
class FaceDetection:
    """Armazena o resultado de uma única detecção de rosto.

    Atributos:
        x1: Borda esquerda da caixa delimitadora (pixels).
        y1: Borda superior da caixa delimitadora (pixels).
        x2: Borda direita da caixa delimitadora (pixels).
        y2: Borda inferior da caixa delimitadora (pixels).
        confidence: Confiança da detecção YOLO (entre 0 e 1).
    """

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        """Largura da caixa delimitadora em pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Altura da caixa delimitadora em pixels."""
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        """Área da caixa delimitadora em pixels²."""
        return self.width * self.height

    @property
    def center(self) -> Tuple[int, int]:
        """Centro (cx, cy) da caixa delimitadora."""
        return (self.x1 + self.width // 2, self.y1 + self.height // 2)

    def to_xyxy(self) -> Tuple[int, int, int, int]:
        """Retorna as coordenadas como tupla (x1, y1, x2, y2)."""
        return (self.x1, self.y1, self.x2, self.y2)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """Recorta a região do rosto de um frame BGR do OpenCV.

        Args:
            frame: Array numpy uint8 BGR de forma (H, W, 3).

        Returns:
            Sub-array recortado contendo apenas o rosto.
        """
        return frame[self.y1 : self.y2, self.x1 : self.x2]


# ---------------------------------------------------------------------------
# Detector principal
# ---------------------------------------------------------------------------

class YOLOFaceDetector:
    """Detector de rostos em tempo real baseado no YOLO11n-face.

    Envolve o Ultralytics YOLO com uma API simples que retorna objetos
    FaceDetection, com filtragem por tamanho e margem configurável.

    Args:
        model_path: Caminho para o arquivo .pt do YOLO11n-face, ou um
            identificador reconhecido pelo Ultralytics (ex: "yolov8n-face.pt").
            Se o arquivo não existir localmente, o Ultralytics tenta baixar.
        conf_threshold: Confiança mínima para aceitar uma detecção (padrão 0.5).
        iou_threshold: IoU para o NMS eliminar detecções sobrepostas (padrão 0.45).
        min_face_size: Tamanho mínimo do lado da caixa em pixels; detecções
            menores são descartadas (padrão 40).
        face_padding: Margem fracionária ao redor da caixa (padrão 0.1 = 10%).
            Ajuda a capturar mais contexto do rosto.
        device: "cuda" (GPU) ou "cpu". Cai para CPU se não houver GPU.
        half: Usa FP16 na GPU para inferência mais rápida (padrão False).
    """

    def __init__(
        self,
        model_path: str | Path = "yolo11n-face.pt",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        min_face_size: int = 40,
        face_padding: float = 0.1,
        device: str = "cuda",
        half: bool = False,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.min_face_size = min_face_size
        self.face_padding = face_padding

        # Verifica se a GPU está disponível; caso contrário, usa CPU
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        # FP16 só funciona na GPU
        self.half = half and (device != "cpu")

        self._model = YOLO(str(model_path))
        self._model.to(self.device)
        if self.half:
            self._model.model.half()

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def detect(
        self,
        frame: np.ndarray,
        max_faces: Optional[int] = None,
    ) -> List[FaceDetection]:
        """Detecta todos os rostos em um frame BGR do OpenCV.

        Args:
            frame: Array numpy uint8 BGR de forma (H, W, 3).
            max_faces: Se definido, retorna apenas as top-N detecções
                ordenadas por confiança (maior primeiro).

        Returns:
            Lista de FaceDetection ordenada por confiança decrescente.
            Lista vazia quando nenhum rosto passa pelos filtros.
        """
        if frame is None or frame.size == 0:
            return []

        frame_h, frame_w = frame.shape[:2]

        results = self._model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            half=self.half,
            verbose=False,   # silencia os logs do Ultralytics
            stream=False,
        )

        detections: List[FaceDetection] = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()   # coordenadas (N, 4)
            confs = result.boxes.conf.cpu().numpy()        # confianças (N,)

            for (x1, y1, x2, y2), conf in zip(boxes_xyxy, confs):
                det = self._make_detection(
                    x1, y1, x2, y2, float(conf), frame_w, frame_h
                )
                if det is not None:
                    detections.append(det)

        # Ordena pelo mais confiante primeiro
        detections.sort(key=lambda d: d.confidence, reverse=True)

        if max_faces is not None:
            detections = detections[:max_faces]

        return detections

    def detect_largest(self, frame: np.ndarray) -> Optional[FaceDetection]:
        """Detecta apenas o maior rosto no frame (pela área da caixa).

        Útil em cenários de uma só pessoa, onde queremos o rosto principal.

        Args:
            frame: Array numpy uint8 BGR.

        Returns:
            FaceDetection com a maior área, ou None se nenhum rosto for encontrado.
        """
        detections = self.detect(frame)
        if not detections:
            return None
        return max(detections, key=lambda d: d.area)

    # ------------------------------------------------------------------
    # Métodos internos
    # ------------------------------------------------------------------

    def _make_detection(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        conf: float,
        frame_w: int,
        frame_h: int,
    ) -> Optional[FaceDetection]:
        """Aplica margem, limita ao frame e filtra pelo tamanho mínimo.

        Args:
            x1, y1, x2, y2: Coordenadas brutas da caixa (float).
            conf: Confiança da detecção.
            frame_w: Largura do frame (para limitar as coordenadas).
            frame_h: Altura do frame (para limitar as coordenadas).

        Returns:
            FaceDetection se passar o filtro de tamanho, senão None.
        """
        box_w = x2 - x1
        box_h = y2 - y1

        # Adiciona a margem fracionária ao redor da caixa
        if self.face_padding > 0.0:
            pad_x = box_w * self.face_padding
            pad_y = box_h * self.face_padding
            x1 -= pad_x
            y1 -= pad_y
            x2 += pad_x
            y2 += pad_y

        # Garante que as coordenadas não saiam dos limites do frame
        x1 = int(max(0, x1))
        y1 = int(max(0, y1))
        x2 = int(min(frame_w, x2))
        y2 = int(min(frame_h, y2))

        # Descarta rostos muito pequenos (provavelmente falsos positivos)
        if (x2 - x1) < self.min_face_size or (y2 - y1) < self.min_face_size:
            return None

        return FaceDetection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf)

    # ------------------------------------------------------------------
    # Aquecimento (warm-up)
    # ------------------------------------------------------------------

    def warmup(self, img_size: Tuple[int, int] = (640, 640)) -> None:
        """Executa uma passagem com imagem vazia para inicializar os kernels CUDA.

        Chame isso uma vez antes do loop de inferência para evitar
        um pico de latência no primeiro frame real.

        Args:
            img_size: (altura, largura) da imagem fictícia.
        """
        dummy = np.zeros((*img_size, 3), dtype=np.uint8)
        self.detect(dummy)

    # ------------------------------------------------------------------
    # Representação
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"YOLOFaceDetector("
            f"device={self.device}, "
            f"conf={self.conf_threshold}, "
            f"iou={self.iou_threshold}, "
            f"tamanho_min={self.min_face_size}px, "
            f"margem={self.face_padding:.0%}, "
            f"half={self.half})"
        )


# ---------------------------------------------------------------------------
# Fábrica a partir do config.yaml
# ---------------------------------------------------------------------------

def build_face_detector(cfg: dict) -> YOLOFaceDetector:
    """Constrói um YOLOFaceDetector a partir do dicionário de configuração.

    Args:
        cfg: Dicionário carregado do config.yaml.

    Returns:
        Instância configurada de YOLOFaceDetector.
    """
    inf_cfg = cfg["inference"]
    device = inf_cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    return YOLOFaceDetector(
        model_path="yolo11n-face.pt",
        conf_threshold=float(inf_cfg["conf_threshold"]),
        iou_threshold=float(inf_cfg["iou_threshold"]),
        min_face_size=int(inf_cfg["min_face_size"]),
        face_padding=float(inf_cfg["face_padding"]),
        device=device,
        half=bool(inf_cfg.get("half_precision", False)),
    )
