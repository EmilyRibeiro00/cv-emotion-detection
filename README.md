# Detecção de Expressões Faciais em Tempo Real

Sistema de reconhecimento de emoções que combina detecção de rostos com YOLO e classificação de expressões faciais com CNNs pré-treinadas. Implementa busca automática de hiperparâmetros e parâmetros arquiteturais via Optuna, rastreamento de experimentos com Weights & Biases e demo ao vivo por webcam.

---

## Estrutura de pastas

```
emotion_detection/
│
├── config.yaml                  # Todas as configurações (modelo, treino, Optuna, WandB)
├── train.py                     # Ponto de entrada: treina os 4 backbones com K-Fold
├── webcam_demo.py               # Demo ao vivo: webcam → YOLO → EmotionCNN → bounding box
│
├── models/
│   ├── emotion_cnn.py           # EmotionCNN: backbone + cabeça classificadora
│   └── face_detector.py         # YOLOFaceDetector: detecta rostos em frames BGR
│
├── data/
│   ├── dataset.py               # FERPlusDataset: carrega CSV + imagens, resolve rótulos
│   ├── datamodule.py            # FERPlusDataModule: K-Fold estratificado + DataLoaders
│   └── preprocessing.py         # Pipelines de transformação (treino / val / inferência)
│
├── training/
│   ├── trainer.py               # Trainer: loop treino/validação, AMP, WandB
│   ├── callbacks.py             # ProgressiveUnfreezing, ModelCheckpoint, EarlyStopping
│   └── optuna_search.py         # Busca Optuna: hiperparâmetros + parâmetros arquiteturais
│
├── evaluation/
│   ├── metrics.py               # Precisão, Recall, F1, Matriz de Confusão, AUC-ROC
│   └── plots.py                 # Curvas de loss, ROC, barras F1, resumo K-Fold
│
├── inference/
│   ├── pipeline.py              # EmotionPipeline: YOLO + EmotionCNN frame a frame
│   └── visualizer.py            # Desenha bounding boxes, barras de probabilidade, FPS
│
├── checkpoints/                 # Pesos salvos por backbone e fold
│   ├── efficientnet_b0/
│   ├── resnet50/
│   ├── mobilenet_v3_large/
│   └── ghostnet/
│
└── logs/                        # Gráficos e banco de dados do Optuna
    ├── efficientnet_b0/
    ├── resnet50/
    ├── mobilenet_v3_large/
    └── ghostnet/
```

---

## Visão geral da arquitetura

```
                        ┌─────────────────────────────────────┐
                        │          FASE DE TREINO             │
                        │                                     │
  FERPlus Dataset ──────►  FERPlusDataModule                  │
  (48×48 cinza)         │   └─ StratifiedKFold (5 folds)     │
                        │   └─ WeightedRandomSampler          │
                        │   └─ MixUp (data augmentation)      │
                        │           │                         │
                        │    ┌──────▼──────┐                  │
                        │    │  EmotionCNN │  × 4 backbones   │
                        │    │  (ver abaixo)│                 │
                        │    └──────┬──────┘                  │
                        │           │                         │
                        │    ProgressiveUnfreezing            │
                        │    Fase 1 → Fase 2 → Fase 3        │
                        │           │                         │
                        │    Optuna (hiperparâmetros          │
                        │           + parâmetros arq.)        │
                        │           │                         │
                        │    Métricas por fold:               │
                        │    Recall · Precisão · F1           │
                        │    Matriz Confusão · AUC-ROC        │
                        └─────────────────────────────────────┘

                        ┌─────────────────────────────────────┐
                        │          DEMO AO VIVO               │
                        │                                     │
  Webcam ──────────────►  YOLOFaceDetector (yolo11n-face.pt) │
  (frame BGR)           │   └─ Detecta todos os rostos        │
                        │   └─ Aplica margem + filtro tamanho │
                        │           │                         │
                        │    Recorte de cada rosto            │
                        │    BGR→RGB → resize 224×224         │
                        │    → normalização ImageNet          │
                        │           │                         │
                        │    EmotionCNN (checkpoint treinado) │
                        │    → softmax → emoção + confiança   │
                        │           │                         │
                        │    Bounding box + rótulo + barras   │
                        └─────────────────────────────────────┘
```

---

## EmotionCNN — modelo de classificação

### Arquitetura

```
Entrada: imagem 224×224×3 (RGB, normalizada ImageNet)
        │
        ▼
┌───────────────────┐
│   Backbone        │  ← pré-treinado no ImageNet (4 opções)
│   (feature        │
│   extractor)      │
└────────┬──────────┘
         │  vetor de características
         ▼
┌───────────────────┐
│ Global Avg Pool   │  AdaptiveAvgPool2d(1)
└────────┬──────────┘
         │  (B, C)  — C depende do backbone
         ▼
┌───────────────────────────────────────┐
│  Cabeça Classificadora               │
│                                       │
│  Dropout(p=0.4)                       │
│  Linear(C → hidden_dim)               │  ← parâmetro arquitetural
│  ReLU                                 │    pesquisado pelo Optuna
│  Dropout(p=0.3)                       │
│  Linear(hidden_dim → 7)               │
└────────┬──────────────────────────────┘
         │
         ▼
  logits (7 emoções)
```

### Os 4 backbones

| Backbone | Parâmetros | FLOPs | Canais saída | Característica |
|---|---|---|---|---|
| **EfficientNet-B0** | 5,3M | 390M | 1 280 | Melhor equilíbrio acurácia/tamanho |
| **ResNet-50** | 25,6M | 4,1G | 2 048 | Arquitetura residual clássica |
| **MobileNetV3-Large** | 5,4M | 219M | 960 | Otimizado para dispositivos móveis |
| **GhostNet-1.0** | 5,2M | 141M | 1 280 | Ultra-leve (requer `pip install timm`) |

O parâmetro `hidden_dim` (256 / 512 / 1 024) é pesquisado pelo Optuna como parâmetro **arquitetural**, seguindo o conceito da AnyNet de separar o espaço de design da rede dos hiperparâmetros de treino.

---

## Transfer Learning — Descongelamento Progressivo

O treino passa por **3 fases automáticas** controladas pelo callback `ProgressiveUnfreezing`:

```
Época  0 –  4  │ FASE 1 — Feature Extraction
               │   Backbone 100% congelado
               │   Apenas a cabeça classificadora treina
               │   lr_cabeça = 1e-3

Época  5 – 14  │ FASE 2 — Fine-Tuning Parcial
               │   Último grupo de blocos desbloqueado:
               │     EfficientNet: features[6, 7, 8]
               │     ResNet-50:    layer4
               │     MobileNetV3:  features[-3:]
               │     GhostNet:     blocks[-1] + conv_head
               │   lr_cabeça = 1e-3  │  lr_backbone = 1e-4

Época 15+      │ FASE 3 — Fine-Tuning Completo
               │   Rede inteira desbloqueada
               │   lr_cabeça = 1e-3  │  lr_backbone = 1e-5
               │   (lr muito baixo para não destruir pesos ImageNet)
```

**Por que taxas diferentes por grupo?** A cabeça começa do zero e precisa de lr alto para convergir rápido. O backbone já sabe reconhecer features visuais (bordas, texturas, formas) e precisa de lr baixo para apenas se especializar em rostos/emoções sem esquecer o que aprendeu.

---

## Busca de Hiperparâmetros e Parâmetros Arquiteturais (Optuna)

O Optuna pesquisa simultaneamente dois tipos de parâmetros:

**Hiperparâmetros de treino** (não definem a rede, só como ela aprende):
| Parâmetro | Espaço de busca |
|---|---|
| `lr` | log-uniforme [1e-5, 1e-2] |
| `dropout1` | uniforme [0.2, 0.6] |
| `dropout2` | uniforme [0.1, 0.5] |
| `weight_decay` | log-uniforme [1e-6, 1e-2] |
| `batch_size` | categórico {32, 64, 128} |

**Parâmetros arquiteturais** (definem a capacidade da rede — conceito AnyNet):
| Parâmetro | Espaço de busca |
|---|---|
| `hidden_dim` | categórico {256, 512, 1 024} |

O estudo usa **TPESampler** (busca bayesiana) e **MedianPruner** (descarta trials ruins cedo). Os resultados são persistidos em `logs/optuna.db` e podem ser retomados em sessões futuras.

---

## Dataset — FERPlus

O FERPlus é uma versão melhorada do FER2013. Cada imagem foi rotulada por **10 anotadores independentes** (em vez de 1 no FER2013 original), resultando em rótulos mais confiáveis.

**Estrutura:**
```
data/ferplus/
├── FER2013Train/   label.csv  +  *.png   (~28 000 imagens)
├── FER2013Valid/   label.csv  +  *.png   (~3 500 imagens)
└── FER2013Test/    label.csv  +  *.png   (~3 500 imagens)
```

**7 emoções classificadas:**

| Índice | Emoção | Índice | Emoção |
|---|---|---|---|
| 0 | neutral | 4 | angry |
| 1 | happy | 5 | disgust |
| 2 | surprise | 6 | fear |
| 3 | sad | | |

**Rótulo final:** voto majoritário entre os 10 anotadores (configável para probabilidade suave via `voting_scheme: probability`).

**Pré-processamento:**
- Imagem original: 48×48 pixels em escala de cinza
- Conversão: cinza → RGB (replica o canal 3×)
- Redimensionamento: 48 → 246 → crop aleatório 224 (treino) / direto 224 (val)
- Normalização: média e desvio ImageNet `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)`

**Data augmentation (apenas treino):**
```
RandomHorizontalFlip(p=0.5)
RandomRotation(±15°)
ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)
RandomErasing(p=0.2)   ← simula oclusão parcial do rosto
MixUp(alpha=0.2)       ← mistura 2 imagens + rótulos linearmente
```

**Balanceamento:** `WeightedRandomSampler` garante que emoções raras (disgust, fear) apareçam com frequência proporcional a happy/neutral durante o treino.

---

## Experimentos e Métricas

### Protocolo de validação

**Validação cruzada estratificada K-Fold (k=5)** mantendo a proporção de classes em cada fold.

Para cada fold:
- Sensibilidade (Recall) por classe e macro
- Precisão por classe e macro
- F1-score por classe e macro
- Matriz de confusão (7×7)
- Curva de loss (treino vs validação)
- AUC-ROC por classe (one-vs-rest)

### Tabela resumo gerada automaticamente

```
════════════════════════════════════════════════════════════════════════════
TABELA RESUMO — 4 MODELOS × 5 EXECUÇÕES (validação cruzada K-Fold)
════════════════════════════════════════════════════════════════════════════
Modelo                      Exec   Precisão     Recall   F1-Score   Acurácia
────────────────────────────────────────────────────────────────────────────
efficientnet_b0                0     0.XXXX     0.XXXX     0.XXXX     0.XXXX
efficientnet_b0                1     ...
  ↳ MÉDIA                    ---     0.XXXX     0.XXXX     0.XXXX     0.XXXX
────────────────────────────────────────────────────────────────────────────
resnet50                       0     ...
...
```

---

## Demo ao Vivo — Pipeline de Inferência

```
Frame BGR (webcam/vídeo)
        │
        ▼
YOLOFaceDetector
  ├─ YOLO11n-face.pt
  ├─ conf_threshold = 0.50
  ├─ iou_threshold  = 0.45
  ├─ min_face_size  = 40 px
  └─ face_padding   = 10%
        │
        ▼  Lista de FaceDetection [(x1,y1,x2,y2,conf), ...]
        │
        ▼
Recorte de cada rosto → BGR→RGB → PIL → transform (resize+normalize)
        │
        ▼  Tensor (N, 3, 224, 224)  — lote de todos os rostos do frame
        │
        ▼
EmotionCNN.eval()  [FP16 na GPU se disponível]
        │
        ▼  logits (N, 7) → softmax → probabilidades
        │
        ▼
Visualizador
  ├─ Bounding box colorido por emoção
  ├─ Rótulo: "happy 94%"
  ├─ Barras de probabilidade das 7 emoções
  ├─ Contador de rostos detectados
  └─ FPS + latência (YOLO ms | CNN ms | total ms)
```

---

## Como Rodar

### Localmente

```bash
# 1. Instalar dependências
pip install torch torchvision optuna wandb ultralytics \
            scikit-learn seaborn pandas Pillow opencv-python timm

# 2. Colocar o dataset em data/ferplus/
#    Estrutura esperada:
#      data/ferplus/FER2013Train/label.csv + *.png
#      data/ferplus/FER2013Valid/label.csv + *.png
#      data/ferplus/FER2013Test/label.csv  + *.png

# 3. Treino completo (4 backbones × 5 folds)
python train.py --no-wandb

# 4. Só um backbone específico
python train.py --backbone efficientnet_b0 --no-wandb

# 5. Só um fold (iteração rápida para testar)
python train.py --backbone efficientnet_b0 --fold 0 --no-wandb

# 6. Com busca Optuna antes do treino
python train.py --optuna --no-wandb

# 7. Demo ao vivo pela webcam
python webcam_demo.py
python webcam_demo.py --checkpoint checkpoints/efficientnet_b0/best_fold0.pt
python webcam_demo.py --source video.mp4 --save saida.avi
```

---

### Google Colab — passo a passo

> GPU gratuita (T4). Sessão dura até 12 h. Arquivos somem ao fechar — salve os checkpoints no Drive.

#### Passo 1 — Abrir um notebook e ativar GPU

`Ambiente de execução` → `Alterar tipo de ambiente de execução` → **GPU** → Salvar

#### Passo 2 — Montar o Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

#### Passo 3 — Enviar e descompactar o projeto

No seu PC, comprima a pasta `emotion_detection` em `emotion_detection.zip`.  
Faça upload para o Google Drive. Depois no Colab:

```bash
!unzip "/content/drive/MyDrive/emotion_detection.zip" -d /content/
%cd /content/emotion_detection
```

#### Passo 4 — Instalar dependências

```bash
!pip install -q optuna wandb ultralytics scikit-learn seaborn timm
# torch e torchvision já vêm pré-instalados no Colab
```

#### Passo 5 — Baixar o dataset FERPlus via Kaggle API

Obtenha seu token em kaggle.com → Account → Create API Token (baixa `kaggle.json`).

```python
# Faz upload do kaggle.json
from google.colab import files
files.upload()   # selecione o kaggle.json baixado
```

```bash
!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Baixa e descompacta o FERPlus
!kaggle datasets download -d arnabkumarroy02/ferplus \
        -p data/ferplus --unzip

# Confirma a estrutura
!ls data/ferplus/
# esperado: FER2013Train/  FER2013Valid/  FER2013Test/
```

#### Passo 6 — Verificar GPU

```python
import torch
print(torch.cuda.is_available())        # deve imprimir True
print(torch.cuda.get_device_name(0))    # ex: Tesla T4
```

#### Passo 7 — Treinar

```bash
# Teste rápido (1 backbone, 1 fold ~10 min)
!python train.py --backbone efficientnet_b0 --fold 0 --no-wandb

# Treino completo dos 4 modelos
!python train.py --no-wandb

# Com Optuna + WandB (faça wandb.login() antes)
!python train.py --optuna
```

#### Passo 8 — Ver os gráficos

```python
from IPython.display import Image, display

display(Image("logs/efficientnet_b0/loss_fold0.png"))
display(Image("logs/efficientnet_b0/cm_fold0.png"))
display(Image("logs/efficientnet_b0/roc_fold0.png"))
```

#### Passo 9 — Salvar checkpoints no Drive (evita perder ao fechar)

```bash
!cp -r checkpoints/ "/content/drive/MyDrive/emotion_checkpoints/"
!cp -r logs/       "/content/drive/MyDrive/emotion_logs/"
```

> **Webcam:** não funciona no Colab. Rode `webcam_demo.py` localmente após copiar os checkpoints do Drive.

---

### Kaggle Notebook — passo a passo

> GPU gratuita (P100 ou T4). Sessão dura até 9 h. Saída persistida em `/kaggle/working/`.

#### Passo 1 — Criar um novo notebook

Acesse kaggle.com → **Code** → **New Notebook**

#### Passo 2 — Ativar GPU

No painel direito: **Session options** → Accelerator → **GPU T4 x2** (ou P100) → Save

#### Passo 3 — Adicionar o dataset FERPlus

No painel direito: **Add data** → pesquise `ferplus arnabkumarroy02` → **Add**

O dataset ficará disponível em:
```
/kaggle/input/ferplus/
  FER2013Train/
  FER2013Valid/
  FER2013Test/
```

#### Passo 4 — Fazer upload do código como dataset

No seu PC, comprima apenas o código (sem `data/` e `checkpoints/`):
```bash
# No terminal do seu PC
zip -r emotion_code.zip emotion_detection/ \
    --exclude "emotion_detection/data/*" \
    --exclude "emotion_detection/checkpoints/*" \
    --exclude "emotion_detection/logs/*"
```

No Kaggle: **Add data** → **Upload** → faça upload do `emotion_code.zip`  
O código ficará em `/kaggle/input/emotion-code/emotion_code.zip`

#### Passo 5 — Células do notebook

**Célula 1 — Descompactar e entrar na pasta**
```bash
%%bash
cp -r /kaggle/input/emotion-code/emotion_code.zip /kaggle/working/
cd /kaggle/working/
unzip -q emotion_code.zip
```

```python
import os
os.chdir("/kaggle/working/emotion_detection")
```

**Célula 2 — Instalar dependências**
```bash
!pip install -q optuna wandb ultralytics scikit-learn seaborn timm
```

**Célula 3 — Ajustar o caminho do dataset no config**

O FERPlus no Kaggle fica em `/kaggle/input/ferplus/`, não em `data/ferplus/`.  
Ajuste antes de treinar:

```python
import yaml, re

with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

cfg["paths"]["dataset_root"] = "/kaggle/input/ferplus"
cfg["paths"]["checkpoint_dir"] = "/kaggle/working/checkpoints"
cfg["paths"]["logs_dir"] = "/kaggle/working/logs"

with open("config.yaml", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

print("Paths atualizados.")
```

**Célula 4 — Verificar GPU**
```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

**Célula 5 — Treinar**
```bash
# Teste rápido (1 backbone, 1 fold)
!python train.py --backbone efficientnet_b0 --fold 0 --no-wandb

# Treino completo
!python train.py --no-wandb
```

**Célula 6 — Ver gráficos**
```python
from IPython.display import Image, display

display(Image("/kaggle/working/logs/efficientnet_b0/cm_fold0.png"))
display(Image("/kaggle/working/logs/efficientnet_b0/loss_fold0.png"))
```

**Célula 7 — (Opcional) WandB**
```python
import wandb
wandb.login()   # insira seu API key quando solicitado
```
```bash
!python train.py --backbone efficientnet_b0 --fold 0
```

> Os arquivos em `/kaggle/working/` ficam disponíveis para download após a sessão  
> via **Output** → **Download** no painel do notebook.

---

### Comparativo das plataformas

| | Local | Google Colab | Kaggle |
|---|---|---|---|
| GPU | própria | T4 grátis (12h) | T4/P100 grátis (9h) |
| Dataset | manual | Kaggle API | direto pela UI |
| Persistência | disco local | Google Drive | `/kaggle/working/` |
| Webcam demo | ✅ | ❌ | ❌ |
| Internet no treino | ✅ | ✅ | requer ativar |
| Limite de sessão | — | ~12 h | 9 h |

---

### Controles da demo ao vivo (teclado)

| Tecla | Ação |
|---|---|
| `Q` / `ESC` | Encerrar |
| `S` | Salvar screenshot |
| `P` | Pausar / retomar |
| `B` | Ativar/desativar barras de probabilidade |
| `F` | Ativar/desativar contador de FPS |

---

## Configuração (`config.yaml`)

Os principais parâmetros ajustáveis:

```yaml
model:
  backbone: "efficientnet_b0"     # backbone para inferência/webcam
  backbone_options:               # backbones comparados no treino
    - "efficientnet_b0"
    - "resnet50"
    - "mobilenet_v3_large"
    - "ghostnet"
  hidden_dim: 512                 # capacidade da cabeça (parâmetro arquitetural)

training:
  epochs: 50
  k_folds: 5
  lr: 1e-3
  early_stopping_patience: 7

  progressive_unfreezing:
    phase1_epochs: 5              # épocas com backbone congelado
    phase2_epochs: 10             # épocas com descongelamento parcial
    phase2_lr: 1e-4
    phase3_lr: 1e-5

optuna:
  n_trials: 30
  search_space:
    hidden_dim_choices: [256, 512, 1024]   # parâmetro arquitetural
    lr_min: 1.0e-5
    lr_max: 1.0e-2
```

---

## Equipe

Grupo 01 — Disciplina de Visão Computacional 2026.1

- Sarah
- Amanda
- Emily
- Beneilton
