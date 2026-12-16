# Pixel-Depth

Estimação de profundidade usando os blocos **UND do PixelSeg/PixelUMM** (RMSNorm,
GQA, MRoPE, SwiGLU) como backbone, com as cabeças de decodificação do
**Depth Anything 3 (DA3)**.

O projeto tem **três frentes de trabalho**, que partilham o mesmo pacote Python:

| Frente | Pergunta que responde | Código | Guia |
| --- | --- | --- | --- |
| **1. Modelo Pixel-Depth** | Como é o modelo multivista completo (profundidade + raios + câmera) e como treiná-lo? | `pixel_depth/model/`, `pixel_depth/cli.py` | [docs/modelo_pixel_depth.md](docs/modelo_pixel_depth.md) |
| **2. Comparação de backbones** | No NYUv2, o backbone UND/PixelUMM é melhor ou pior que DINOv2 e DINOv3? | **`train.py`, `test.py`**, `pixel_depth/comparison/` | [docs/comparacao_backbones.md](docs/comparacao_backbones.md) |
| **3. Altura de vegetação (Depth2CHM)** | Os mesmos backbones estimam a altura da vegetação (CHM LiDAR) a partir de SuperDove 3 m? | **`train_chm.py`**, `pixel_depth/chm/`, `scripts/chm/treinar_chm.sh` | topo de `train_chm.py`; dados em `7_dataset/LEIA_ME.md` |

A frente 2 é a que `scripts/comparison/treinar_local.sh` executa: ele chama o `train.py`.

**Para entender o que é feito, leia primeiro `train.py` e depois `test.py`.** O topo de cada
um explica o experimento, e o código segue os passos numerados:

- `train.py`: o que treina e com qual learning rate → modelo e pesos pré-treinados →
  loop de épocas (loss, otimizador, validação, best.pt) → chama o teste.
- `test.py`: carrega o best.pt → prediz as imagens de teste → AbsRel / RMSE / δ₁ por
  imagem → test.json. Também roda sozinho para reavaliar um experimento.

## Mapa das pastas

```text
pixel-depth/
├── README.md                  este arquivo
├── train.py                   ★ TREINO da comparação de backbones (leia primeiro)
├── test.py                    ★ AVALIAÇÃO no conjunto de teste (chamado pelo train.py)
├── pyproject.toml             instalação do pacote (pip install -e .)
│
├── pixel_depth/               O CÓDIGO (pacote Python)
│   ├── cli.py                 comando `pixel-depth`: train / evaluate / infer / architecture
│   ├── losses.py              perdas e métricas (AbsRel, RMSE, δ₁…), usadas por tudo
│   ├── model/                 a arquitetura Pixel-Depth
│   │   ├── config.py            hiperparâmetros (PixelDepthConfig)
│   │   ├── layers.py            RMSNorm, atenção GQA, MRoPE, SwiGLU (vindos do PixelSeg)
│   │   ├── backbone.py          patches → blocos UND com atenção local/global entre vistas
│   │   ├── network.py           PixelDepth = backbone + cabeça DualDPT + câmera
│   │   └── diagram.py           desenha a arquitetura em SVG
│   ├── data/                  leitura de dados
│   │   ├── npz_dataset.py       amostras .npz listadas em manifestos CSV (frente 1)
│   │   └── nyu.py               download e leitura do NYUv2 (frente 2)
│   ├── comparison/            peças usadas por train.py / test.py (frente 2)
│   │   ├── backbones.py         monta DINOv2, DINOv3, Pixel-Depth e DA3 com o mesmo decoder DPT
│   │   ├── pretrained.py        lê o manifesto de pesos, confere SHA-256, carrega os pesos
│   │   ├── pixelumm.py          adapta o backbone UND do PixelUMM 8B
│   │   ├── lora.py              LoRA e congelamento do backbone
│   │   ├── resources.py         estimativa de memória/disco e escolha do otimizador
│   │   ├── settings.py          opções do train.py e o que treina em cada rodada
│   │   ├── run_files.py         run.json, best.pt, last.pt e retomada de treinos
│   │   ├── report.py            comparison.md / .csv / .json
│   │   └── gallery.py           galeria HTML/PNG de exemplos
│   └── third_party/           código copiado de outros projetos (DA3, DINOv2, DINOv3) — não editar
│
├── configs/
│   ├── model/                 tamanhos do modelo Pixel-Depth (small, mono, small_nyu, qwen3_8b_upstream)
│   └── pretrained_weights/    onde estão os pesos pré-treinados: local.json (este PC),
│                              offline.json (cluster), example.json (modelo)
│
├── scripts/                   o que você executa
│   ├── comparison/            frente 2
│   │   ├── treinar_local.sh     ★ chama train.py com as opções do protocolo v2 (treinar | plano | validar)
│   │   ├── download_pretrained.py  baixa os pesos DINOv2 / DINOv3 / PixelUMM
│   │   ├── validate_pixelumm_8b.py um passo real do PixelUMM 8B para medir memória
│   │   ├── validate_setup.py    validação rápida de todos os fluxos (usada no cluster)
│   │   └── compare_nyu.sh       protocolo antigo DA3 vs Pixel-Depth
│   └── da3_style/             frente 1
│       ├── treinar_da3_style.sh treino completo profundidade + raios + teacher no NYUv2
│       ├── prepare_nyu_da3.py   converte o NYUv2 em amostras .npz
│       └── generate_teacher_labels.py  pseudo-profundidade do teacher DA3
│
├── deucalion/                 execução no cluster Deucalion (FCT), sem internet
├── tests/                     testes automáticos (pytest)
├── docs/                      guias (ver abaixo), diagrama e PDF da metodologia
└── reports/                   relatórios de validações já executadas (ver reports/README.md)
```

Pastas locais, fora do git (podem não existir em outra máquina):
`runs/` (resultados de treinos), `pretrained/` (pesos), `dados_nyu/` (NYUv2),
`vendor/` (clones completos dos repositórios originais), `artifacts/` (pacotes
gerados para o cluster), `.codex-backups/` (backups de sincronizações).
`BACKBONE_PROVENANCE.json` na raiz é uma cópia idêntica de
`pixel_depth/third_party/BACKBONE_PROVENANCE.json`.

## Comandos mais usados

Todos a partir da raiz do projeto, com o ambiente Python ativado.

| Quero… | Comando |
| --- | --- |
| Ver o plano da comparação, sem treinar | `bash scripts/comparison/treinar_local.sh plano` |
| Rodar a comparação completa (27 treinos) | `bash scripts/comparison/treinar_local.sh treinar` |
| Diagnóstico curto antes da matriz inteira | `SEEDS=42 INITIALIZATIONS="finetune probe" EPOCHS=10 WORK_DIR=runs/diagnostico-v2 bash scripts/comparison/treinar_local.sh treinar` |
| Reavaliar no teste um experimento já treinado | `python test.py --work-dir runs/comparacao-local-v2 --device cuda` |
| Ver todas as opções do treino | `python train.py --help` |
| Medir um passo do PixelUMM 8B na GPU | `bash scripts/comparison/treinar_local.sh validar` |
| Treinar o modelo Pixel-Depth completo (DA3-style) | `bash scripts/da3_style/treinar_da3_style.sh` |
| Desenhar a arquitetura | `python -m pixel_depth.cli architecture --config configs/model/small.json --output docs/architecture.svg` |
| Rodar os testes | `python -m pytest -q` |

Os resultados da comparação ficam em `runs/comparacao-local-v2/`:
`comparison.md` (tabela resumo), `comparison.csv`, `comparison.json` e
`visuals/index.html` (galeria).

## Instalação

Python ≥ 3.10 e PyTorch ≥ 2.5. Instale antes o PyTorch adequado à sua GPU/CUDA.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[comparison,validation]'
python -m pytest -q
```

Instale **nesta pasta** (`pixel-depth`), não na pasta pai `Pixel-depth`, que tem
o `pyproject.toml` do DA3 original e puxaria dependências que não são usadas aqui.

## Guias

| Guia | Conteúdo |
| --- | --- |
| [docs/comparacao_backbones.md](docs/comparacao_backbones.md) | O experimento de comparação: modelos, inicializações (scratch / finetune / probe), pesos, como executar |
| [docs/execucao_local.md](docs/execucao_local.md) | Protocolo v2 na RTX 3090: o que mudou em relação à rodada anterior, memória e armazenamento |
| [docs/deucalion.md](docs/deucalion.md) | Pacote offline para o cluster Deucalion: instalação, validação na GPU, execução |
| [docs/modelo_pixel_depth.md](docs/modelo_pixel_depth.md) | API do modelo, arquitetura, formato dos dados .npz, treino e avaliação com `pixel-depth` |
| [docs/protocolo_da3_antigo.md](docs/protocolo_da3_antigo.md) | Protocolo antigo (encoder DA3 vs Pixel-Depth, só do zero), mantido para reproduzir runs antigos |
| [reports/README.md](reports/README.md) | O que é cada relatório de validação |
