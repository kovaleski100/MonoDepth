# Relatórios de validações já executadas

Registros históricos (não são gerados pelo treino normal). Nenhum é um resultado
científico: são verificações de que o código e os pesos funcionam.

| Arquivo | O que registra |
| --- | --- |
| `VALIDACAO_FCT.json` | Validação em CPU (16/11/2026): testes + seis treinos curtos Small; log em `validation/pytest-fct.log` |
| `VALIDACAO_PRETREINO.json` | Carregamento dos pesos oficiais DINOv2/DINOv3 Small: forward/backward finitos |
| `PREPARACAO_OFFLINE_FCT.json` | Inspeção do ambiente Deucalion (SO, módulos, PyTorch) e lista de assets do pacote offline com SHA-256 |
| `SINCRONIZACAO_FCT.json`, `SINCRONIZACAO_PRETREINO.json` | Cópias do código para a máquina remota: arquivos verificados e onde ficou o backup |
| `validation/deucalion-2237114/` | Job Slurm 2237114 na A100 80 GB: testes, fluxos Small em CUDA/bf16 e um passo real do PixelUMM 8B |
| `validation/dinov3-approved-*.json` | Validação do checkpoint DINOv3 oficial depois da aprovação da Meta (assets, CPU, CUDA) |
| `validation/local-lora.json` | Estimativa de memória do PixelUMM 8B + LoRA para a GPU local de 24 GB |

Mais contexto em [docs/deucalion.md](../docs/deucalion.md).
