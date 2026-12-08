# pixelpipe: pipeline local de assets pixel art

Prompt → imagem (SD 1.5 + LoRA de pixel art + LCM) → remoção de fundo → pixelização determinística
(tamanho exato, paleta travada, alfa 0/255) → PNG pronto para a engine, com seed e metadados.

```
prompt ─► [1] geração 512px ─► [2] rembg ─► [3] grade + redução por bloco + paleta ─► [4] PNG/sheet/preview
          diffusers + LoRA      (sprites,      (código próprio, sem IA:                  outputs/<data>/<job>/
          + LCM (4-8 steps)      itens)         mesma entrada = mesma saída)
```

## Instalação

Precisa de [uv](https://docs.astral.sh/uv/). Na primeira geração ele baixa ~2,5 GB de modelos (cache do Hugging Face
em `%USERPROFILE%\.cache\huggingface` e do rembg em `%USERPROFILE%\.u2net`).

```powershell
uv sync
uv run pixelpipe info      # mostra o dispositivo (cuda / xpu / cpu) e um benchmark rápido
uv run pytest              # testes do pós-processamento
```

### Dispositivo
Detecção automática: `cuda` (NVIDIA) > `xpu` (GPU Intel) > `cpu`. Para forçar um deles: `--device cpu` ou
`$env:PIXELPIPE_DEVICE="cpu"`.

O `pyproject.toml` instala o PyTorch do índice **XPU** (GPU Intel; também roda em CPU). **Na máquina com a GTX 1650**,
troque o índice para CUDA:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cuda" }

[[tool.uv.index]]
name = "pytorch-cuda"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```
e remova a linha `"triton-xpu"` das dependências e do `[tool.uv.sources]`. Depois rode `uv sync`.

## Uso

```powershell
# Personagem 32x32, 4 variações (seeds 42..45)
uv run pixelpipe gen -p "knight with sword and shield" --preset sprite -n 4

# Item 16x16 na paleta PICO-8, com contorno
uv run pixelpipe gen -p "red health potion" --preset item --size 16 --palette pico8 --outline

# Tile sem costura 32x32 (gera mosaico 3x3 para conferir)
uv run pixelpipe gen -p "cobblestone" --preset tile

# Cenário 192x108 com paleta extraída da própria imagem (32 cores)
uv run pixelpipe gen -p "forest with mountains at sunset" --preset background

# Consistência: variação a partir de um sprite aprovado (img2img)
uv run pixelpipe gen -p "knight with axe" --ref outputs\...\final\00_seed42.png --strength 0.55

# Lote (carrega o modelo uma vez)
uv run pixelpipe batch jobs\example.yaml

# Só pós-processamento (ex.: imagem do Gemini/outra IA)
uv run pixelpipe post imagem.png --size 32 --remove-bg --palette endesga32
uv run pixelpipe post imagem.png --size auto          # detecta a grade e mantém a resolução nativa
uv run pixelpipe post textura.png --size 32 --full --tileable
```

Opções completas: `uv run pixelpipe gen --help`.

## Saídas
```
outputs/2026-12-08/153012_sprite_knight-with-sword/
  raw/       imagem crua da IA (512px)
  nobg/      depois do rembg (sprites e itens)
  final/     PNGs no tamanho exato + sheet.png (spritesheet quando n > 1)
  preview/   ampliado com nearest sobre fundo xadrez (+ _tile3x3 nos tiles)
  meta.json  prompt completo, seed, modelo, preset, tempos e cores usadas
```
Para reproduzir um asset, use o mesmo prompt, seed, modelo e preset do `meta.json`.

## Configuração
- `config/presets.yaml`: sprite, item, tile, background (resolução de geração, tamanho final, template de prompt,
  paleta, remoção de fundo, âncora, tileable).
- `config/models.yaml`: base + LoRAs (formato diffusers ou PEFT), trigger word, LCM liga/desliga. Para usar outro LoRA
  (ex.: baixado do Civitai), aponte `repo` para um repositório do HF ou para uma pasta local com o `.safetensors`.
- `palettes/*.hex`: uma cor `RRGGBB` por linha. Basta jogar aqui paletas do [Lospec](https://lospec.com/palette-list).

## Como funciona a pixelização (`src/pixelpipe/pixelize.py`)
1. **Recorte**: em sprites/itens, recorta pelo alfa e encaixa no canvas alvo preservando a proporção (com padding).
2. **Redução por bloco (`mode`)**: quantiza a imagem grande para a paleta (distância em Lab) e escolhe a cor mais
   frequente de cada bloco. Isso evita as cores "lavadas" do resize comum. `median` faz mediana + quantização e aceita
   dither ordenado.
3. **Alfa**: um pixel fica opaco se a maioria do bloco é opaca. Pixels opacos isolados são removidos.
4. **Grade automática** (`--size auto`): procura a periodicidade das bordas de cor para estimar o tamanho do "pixel".

## Desempenho medido (Core Ultra 7 165U, iGPU Intel via XPU)
| etapa | tempo |
|---|---|
| carregar modelo (SD 1.5 + LoRA + LCM) | 8–15 s |
| 1ª imagem do processo (compila kernels) | 20–50 s |
| demais imagens 512x512, 6 steps | 11–17 s |
| cenário 768x432 | ~23 s |
| rembg (depois do 1º download) | ~2 s |
| pixelização | < 1 s |

Lote com 7 assets (`jobs/example.yaml`): cerca de 2 min 15 s. Pico de memória do iGPU: 2,6 GB. No XPU a matmul
fp16 é cerca de 4,5x mais rápida que a CPU (`pixelpipe info`).

### Particularidades do XPU (GPU Intel)
Neste iGPU, a **indexação avançada com tensores** (`x[arange, idx]`) derruba o driver no torch 2.15+xpu
(`UR_RESULT_ERROR_DEVICE_LOST` / `OUT_OF_DEVICE_MEMORY`). O código contorna isso automaticamente quando o dispositivo
é `xpu`:
- o **text encoder (CLIP)** roda na CPU (uma passada por prompt, rápida) e entrega os embeddings ao UNet no XPU;
- o `scheduler.add_noise` (usado no img2img) roda na CPU.
Em `cuda`/`cpu` nada disso é ativado.

## Ajustes descobertos nos testes
- **Modelo padrão `varo`**: personagens de corpo inteiro mais coerentes. `sedatal` e `base` também funcionam,
  porque a pixelização faz boa parte do trabalho. Compare com `--model`.
- **`erode: 4`** (sprites/itens): tira a franja clara que o rembg deixa no contorno.
- **Preenchimento de buracos**: o rembg às vezes remove áreas internas claras (armadura, olhos). Buracos fechados
  com cor diferente do fundo são devolvidos ao objeto.
- **Tiles**: o template pede "large shapes, few details" e usa `median` + `auto:8`. Sem isso, a textura gerada tem
  detalhes pequenos demais e vira ruído em 32x32.
- **16x16** é apertado para objetos complexos. Prefira 32x32 e reduza à mão se precisar.

## Limitações / próximos passos
- O tileable via padding circular garante continuidade na imagem gerada. A redução por bloco preserva isso quando
  o fator de escala é inteiro (512 → 32 = 16x).
- Fase 2 (melhor na GTX 1650): IP-Adapter para estilo por referência, ControlNet (pose/silhueta) para frames de
  animação, SDXL + `nerijs/pixel-art-xl`.
