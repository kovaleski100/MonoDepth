#!/usr/bin/env bash
# Treino "DA3-style" completo do modelo Pixel-Depth no NYUv2: profundidade + ray map + teacher.
#   1. converte o NYUv2 (.mat) em amostras .npz + manifestos CSV (prepare_nyu_da3.py)
#   2. gera pseudo-profundidade com o teacher DA3MONO-LARGE (generate_teacher_labels.py)
#   3. treina com `pixel-depth train --full-da3` e avalia best.pt no teste
# Passos já feitos (NPZs, rótulos do teacher) são reaproveitados.
# Variáveis opcionais: NYU_ROOT, DATA_DIR, RUN_DIR, CONFIG, NYU_MAT, SPLIT_JSON, DA3_SRC.
set -euo pipefail

PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
NYU_ROOT="${NYU_ROOT:-/home/Mfkovaleski/dados/comparacao-pixel-depth}"
# Código-fonte do DA3 original (pacote depth_anything_3), necessário só para o teacher.
DA3_SRC="${DA3_SRC:-/home/Mfkovaleski/Pixel-depth/src}"
# da3_nyu_eval: NPZs de val/teste incluem o GT original (eval_depth/eval_valid),
# usado pelo evaluate no mesmo protocolo do test.py. O antigo da3_nyu não tem.
DATA_DIR="${DATA_DIR:-$NYU_ROOT/da3_nyu_eval}"
# Um diretório novo por execução: o trainer exige diretório vazio.
RUN_DIR="${RUN_DIR:-$PROJECT/runs/pixel-full-da3-seed42-$(date +%Y%m%d-%H%M%S)}"
CONFIG="${CONFIG:-configs/model/small_nyu.json}"

NYU_MAT="${NYU_MAT:-$NYU_ROOT/downloads/nyu_depth_v2_labeled.mat}"
SPLIT_JSON="${SPLIT_JSON:-$NYU_ROOT/split.json}"

cd "$PROJECT"
source .venv/bin/activate
PYTHON="$PROJECT/.venv/bin/python"

if [[ ! -f "$DATA_DIR/train.csv" || ! -f "$DATA_DIR/val.csv" || ! -f "$DATA_DIR/test.csv" ]]; then
  if [[ ! -f "$NYU_MAT" || ! -f "$SPLIT_JSON" ]]; then
    echo "ERRO: faltam os manifests e os arquivos NYUv2 para gerá-los." >&2
    echo "Esperado: $NYU_MAT e $SPLIT_JSON" >&2
    exit 2
  fi
  echo "Preparando NPZs/manifests NYUv2 em $DATA_DIR" >&2
  "$PYTHON" scripts/da3_style/prepare_nyu_da3.py \
    --labeled-mat "$NYU_MAT" \
    --split-json "$SPLIT_JSON" \
    --output-dir "$DATA_DIR"
fi

for split in train val test; do
  manifest="$DATA_DIR/${split}.csv"
  if [[ ! -f "$manifest" ]]; then
    echo "ERRO: manifesto não encontrado: $manifest" >&2
    exit 2
  fi
done

# Gera pseudo-labels densos do teacher (treino e validação).
# Os nomes *_dense separam estes rótulos dos antigos train_full/val_full,
# que só cobriam os pixels com GT válido. Se já existirem, são reutilizados.
for split in train val; do
  if [[ -f "$DATA_DIR/${split}_full_dense.csv" ]]; then
    echo "Reutilizando $DATA_DIR/${split}_full_dense.csv" >&2
    continue
  fi
  PYTHONPATH="$DA3_SRC" \
  "$PYTHON" scripts/da3_style/generate_teacher_labels.py \
    --manifest "$DATA_DIR/${split}.csv" \
    --output-manifest "$DATA_DIR/${split}_full_dense.csv" \
    --output-dir "$DATA_DIR/${split}_teacher_dense_npz" \
    --model depth-anything/DA3MONO-LARGE \
    --device cuda \
    --process-res 504
done

# Treinamento DA3-style: depth + ray + teacher.
# NYUv2 não possui poses multiview; por isso a config small_nyu desliga a
# cabeça de câmera. O ray map do NYU é constante (intrínsecos fixos do Kinect).
"$PYTHON" -m pixel_depth.cli train \
  --full-da3 \
  --config "$CONFIG" \
  --train-manifest "$DATA_DIR/train_full_dense.csv" \
  --val-manifest "$DATA_DIR/val_full_dense.csv" \
  --output "$RUN_DIR" \
  --epochs 20 \
  --batch-size 1 \
  --workers 4 \
  --lr 1e-4 \
  --weight-decay 0.01 \
  --camera-weight 0.0 \
  --seed 42 \
  --device cuda

# Avaliação do checkpoint selecionado pela validação (não o da última época).
"$PYTHON" -m pixel_depth.cli evaluate \
  --checkpoint "$RUN_DIR/best.pt" \
  --manifest "$DATA_DIR/test.csv" \
  --output "$RUN_DIR/test.json" \
  --device cuda
