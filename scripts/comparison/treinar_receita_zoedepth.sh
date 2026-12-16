#!/usr/bin/env bash
# Pipeline NYU do Depth Anything (ZoeDepth, usado na Tabela 4a do DAv2), mantendo só
# os dados e o split atuais (725 imagens do NYUv2 rotulado, split por cenas).
#
# Tudo o mais segue o repositório Depth-Anything, metric_depth/zoedepth:
#   decoder     DPT do Depth Anything (camadas 2,5,8,11 no ViT-S, saída relativa com ReLU)
#               + cabeça métrica do ZoeDepth: 64 bins softplus, attractors 16/8/4/1
#               (inv, mean, alpha 1000, gamma 2), log-binomial (temp 0,0212-50)  zoedepth_v1.py, config_zoedepth.json
#   loss        SILog 10*sqrt(var + 0,15*média²) sobre todos os pixels do batch,
#               no depth 480x640 com a predição ampliada (align_corners)       trainers/loss.py
#   aumento     rotação ±1°, flip, gamma/brilho/cor                             data/data_mono.py
#   entrada     392x518                                                         img_size do modelo
#   treino      5 épocas, batch 16, AdamW wd 0,01, OneCycle (div 1, pct 0,7,
#               final_div 1e4, momentum 0,85-0,95), clip 0,1, FP32 (use_amp false)
#   lr          1,61e-4; encoder lr/50 = 3,22e-6                                get_lr_params
#   validação   a cada 0,25 época, melhor AbsRel vira best.pt                   validate_every 0.25
#   avaliação   média com a imagem espelhada, upsampling align_corners,
#               recorte Eigen, 1e-3-10 m                                        evaluate.py, utils/misc.py
# Pesos (BACKBONE=dav2, o padrão): encoder E DPT do modelo relativo oficial do
# Depth Anything V2 ViT-S (pretrained/depth_anything_v2_vits.pth); só os bins do ZoeDepth
# começam do zero, e encoder e DPT usam lr/50, como no ZoeDepth.
#
# Dados de treino (TRAIN_DATA, padrão "labeled sync" = uma rodada com cada, para comparar):
#   labeled  as 725 imagens do NYUv2 rotulado (split atual)
#   sync     os frames brutos da lista do ZoeDepth (24.231), sem as cenas de validação
#            (2.126 frames) nem a cena de teste bookstore_0001 (1.383 frames): ~20,7 mil.
#            Baixe antes com: bash scripts/data/baixar_nyu_sync.sh (lidos direto do sync.zip)
# Validação (70 imagens) e teste (654) são os mesmos nos dois casos. Cada um grava em
# $WORK_DIR/<dados>/ e no fim o script mostra os dois test.json lado a lado.
#
# Diferenças que ficam:
#   - o ZoeDepth escolhe o best olhando o teste; aqui a escolha usa as 70 imagens de
#     validação (o teste só é usado no final);
#   - o ZoeDepth treina também na cena de teste bookstore_0001; aqui ela é excluída;
#   - 5 épocas = ~230 passos com labeled e ~6.500 com sync (o ZoeDepth faz ~7.600).
# PixelUMM 8B não cabe com batch 16 nem em FP32: use BATCH_SIZE=1 ACCUMULATE=16 e
# passe --amp bf16 no fim do comando (a SILog então é por imagem).
#
# Uso: bash scripts/comparison/treinar_receita_zoedepth.sh [treinar|plano] [argumentos extras]
# Variáveis: as de treinar_local.sh (BACKBONE, SEEDS, INITIALIZATIONS, ...; aqui o padrão
# é dav2 / 42 / finetune), TRAIN_DATA, SYNC_DIR, BATCH_SIZE, ACCUMULATE, WORKERS.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-treinar}"
if [[ $# -gt 0 ]]; then shift; fi
# Por padrão: Depth Anything V2, finetune, seed 42, uma rodada por conjunto de treino.
# A comparação completa de backbones é explícita, ex.: BACKBONE=todos SEEDS="42 43 44" INITIALIZATIONS="scratch finetune probe".
# (runs/receita-zoedepth tem rodadas da versão incompleta da receita; não reaproveitar.)
BASE_DIR="${WORK_DIR:-$PROJECT_DIR/runs/receita-zoedepth-v2}"
export BACKBONE="${BACKBONE:-dav2}"
export SEEDS="${SEEDS:-42}"
export INITIALIZATIONS="${INITIALIZATIONS:-finetune}"
export HEIGHT="${HEIGHT:-392}"
export WIDTH="${WIDTH:-518}"
export EPOCHS="${EPOCHS:-5}"
read -r -a DATA_LIST <<< "${TRAIN_DATA:-labeled sync}"
# Pasta de cenas já extraída, se houver; senão o próprio sync.zip (lido sem extrair).
SYNC_DIR="${SYNC_DIR:-$PROJECT_DIR/dados_nyu/sync}"
[[ -d "$SYNC_DIR" ]] || SYNC_DIR="$PROJECT_DIR/dados_nyu/sync.zip"
for data in "${DATA_LIST[@]}"; do
  if [[ "$data" == sync && "$MODE" == treinar && ! -e "$SYNC_DIR" ]]; then
    echo "Sem $SYNC_DIR: rode antes bash scripts/data/baixar_nyu_sync.sh (ou defina SYNC_DIR)" >&2; exit 2
  fi
done
for data in "${DATA_LIST[@]}"; do
  echo "=== Dados de treino: $data ===" >&2
  EXTRA_DATA=(--train-data "$data")
  [[ "$data" == sync ]] && EXTRA_DATA+=(--sync-dir "$SYNC_DIR")
  # Os argumentos abaixo vêm depois dos de treinar_local.sh e os substituem.
  WORK_DIR="$BASE_DIR/$data" bash "$PROJECT_DIR/scripts/comparison/treinar_local.sh" "$MODE" \
    --decoder zoedepth \
    --augment --train-target full \
    --loss silog --silog-lambda 0.85 --silog-sqrt --silog-batch \
    --lr-schedule onecycle --clip-grad 0.1 --amp off \
    --lr 1.61e-4 --head-lr 1.61e-4 --finetune-lr 3.22e-6 \
    --batch-size "${BATCH_SIZE:-16}" --accumulate "${ACCUMULATE:-1}" --workers "${WORKERS:-4}" \
    --evaluation zoedepth --validate-every 0.25 \
    "${EXTRA_DATA[@]}" "$@"
done
if [[ "$MODE" == treinar ]]; then
  python - "$BASE_DIR" "${DATA_LIST[@]}" <<'PY'
import json, sys
from pathlib import Path
base, names = Path(sys.argv[1]), sys.argv[2:]
keys = ['raw_abs_rel', 'raw_rmse', 'raw_delta1', 'median_aligned_abs_rel', 'best_epoch', 'optimizer_steps']
print('\nTeste (654 imagens) | ' + ' | '.join(keys))
for name in names:
    for path in sorted((base/name/'runs').glob('*/test.json')):
        r = json.loads(path.read_text())
        print(f"{name:8s} {path.parent.name:24s} " + '  '.join(f'{r[k]:.4g}' for k in keys))
print('Depth Anything V2 ViT-S, Tabela 4a do paper: AbsRel 0.073, RMSE 0.261, delta1 0.961')
PY
fi
