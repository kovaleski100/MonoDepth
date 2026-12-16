#!/usr/bin/env bash
# Baixa os frames brutos do NYUv2 usados pelo ZoeDepth / Depth Anything ("sync" do BTS)
# para dados_nyu/sync.zip (cenas em sync/<cena>/{rgb_XXXXX.jpg,sync_depth_XXXXX.png}).
#
# O zip NÃO é extraído: o treino lê os frames direto dele (--sync-dir dados_nyu/sync.zip).
# Extrair cria ~73 mil arquivos pequenos e, na partilha NFS, cada criação custa ~0,2 s
# (horas só para extrair). Uma pasta já extraída (dados_nyu/sync) também é aceita.
#
# Fonte: README do BTS (github.com/cleinc/bts, pytorch/README.md), arquivo sync.zip no
# Google Drive, id 1AysroWpfISmm-yRFGBgFTrLy6FjQwvwP (6,4 GB).
# O treino usa só os 24.231 frames da lista do ZoeDepth
# (pixel_depth/data/nyudepthv2_train_files_with_gt.txt); o resto do zip é ignorado.
#
# Precisa do gdown (pip install gdown). Se o Google Drive recusar por cota
# ("Too many users have viewed or downloaded this file recently"), baixe pelo navegador
# https://drive.google.com/file/d/1AysroWpfISmm-yRFGBgFTrLy6FjQwvwP/view
# e coloque o arquivo em dados_nyu/sync.zip; rodar o script de novo continua daí.
#
# Uso: bash scripts/data/baixar_nyu_sync.sh      (DEST=... muda a pasta dados_nyu)
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-$PROJECT_DIR/dados_nyu}"
ZIP="$DEST/sync.zip"
FILE_ID=1AysroWpfISmm-yRFGBgFTrLy6FjQwvwP
mkdir -p "$DEST"

if [[ ! -f "$ZIP" ]]; then
  echo "Espaço livre em $DEST: $(df -h "$DEST" | awk 'NR==2{print $4}')"
  python -c 'import gdown' 2>/dev/null || { echo 'Falta o gdown: pip install gdown' >&2; exit 2; }
  # -c retoma um download interrompido (arquivo parcial em $ZIP.part do gdown).
  python -m gdown -c "$FILE_ID" -O "$ZIP"
fi

# Confere que todos os arquivos da lista do ZoeDepth estão no zip (lê só o índice, < 1 s).
cd "$PROJECT_DIR"
python - "$ZIP" <<'PY'
import sys
from pixel_depth.data.nyu_sync import SyncFiles, read_sync_list
samples = read_sync_list()
files = SyncFiles(sys.argv[1], samples[0][0])
missing = [p for pair in samples for p in pair if not files.exists(p)]
print(f'{len(samples)} frames na lista; {len(missing)} arquivos faltando no zip' + (f', ex.: {missing[:3]}' if missing else ''))
sys.exit(1 if missing else 0)
PY
echo "Pronto: treine com --sync-dir $ZIP (não extraia nem apague o zip)."
