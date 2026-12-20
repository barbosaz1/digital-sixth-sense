# Ciclo 9 — Caixas de objetos na demo (issue #2)

Lição: `docs/lessons/09-open-vocabulary-detection.md`. Código escrito pela IA. Decisão do
utilizador: OWLv2, com o download dos pesos (620 MB, Apache-2.0).

## Como correr
```bash
.venv/bin/pip install -e ".[vision]"                              # transformers + scipy
.venv/bin/python scripts/detect_objects.py --video P08_14         # ~5 min, escreve demo/media/P08_14_objects.json
.venv/bin/python scripts/serve_demo.py                            # tecla o liga/desliga as caixas
```
Os pesos ficam em `data/models/hf/` (`HF_HOME`), fora do git.

## B. O que foi implementado
- `scripts/detect_objects.py`:
  - descodifica o vídeo original (1080p) com o ffmpeg a 10 fps e reduz para 960 px
  - corre o OWLv2 com os embeddings de texto em cache, NMS e filtro temporal
  - grava JSON com coordenadas normalizadas
- `demo/index.html`:
  - um canvas por cima do vídeo, redesenhado a cada frame com as caixas do frame amostrado
    ⌊t · 10⌋
  - o interruptor "Objects" (tecla `o`)
  - a amarelo, os objetos cujo nome está nos 3 primeiros do conjunto de nomes previsto
- `pyproject.toml`: o extra `vision`.

## C. Decisões
- **Vocabulário:** os 300 nomes do EPIC, menos 42 sem caixa possível (água, calor, chão,
  parede, cara, receita, …), o que deixa 258. A lista está em `NOT_BOXABLE`.
- **Nomes do EPIC:** têm a forma `cabeça:modificador` (`board:chopping` → "chopping board",
  `machine:sous:vide` → "sous vide machine"). A primeira versão invertia tudo e dava
  "vide sous machine"; ficou corrigido no script e na página.
- **Sem torchvision:** escrevi uma NMS de 15 linhas em PyTorch em vez de instalar mais um
  pacote. Chega para algumas centenas de caixas por frame.
- **Limiar 0,30 (0,35 nas mãos):** escolhido a olhar para uma folha de 6 frames. Abaixo de ~0,30
  estavam quase só erros.

## D. Verificação
- 1519 frames em 316 s (4,8 fps, com a GPU partilhada com a pesquisa de hiperparâmetros do ciclo
  8), 0,73 GB de memória.
- Caixas por frame: 10,2 antes do filtro temporal, 8,1 depois.
- Classes mais frequentes: lava-loiça, tábua de cortar, placa, limão, mão, torneira, tacho,
  faca, copo. Coincidem com o que se vê no vídeo.
- No browser embutido: as caixas seguem o vídeo e os saltos, o interruptor funciona e não há
  erros na consola. A 13,6 s (a encher a chaleira), "tap" e "kettle" ficam amarelos, e a ação
  seguinte real é "turn off tap".

## Casos em que falha (vistos na folha de frames)
- **Confusões entre objetos parecidos:** uma frigideira tapada a ser lida como "hob"; o rolo de
  papel de cozinha como "apron".
- **Objetos dentro do frigorífico, com movimento rápido:** caixas grandes e nomes errados
  ("tray", "egg scotch").
- **Caixas enormes** ("sink", "cupboard") que cobrem meia imagem. Estão certas, mas poluem.
- **Ainda não há uma métrica:** o EPIC tem caixas anotadas (VISOR) só para alguns vídeos. Medir
  o mAP neste vídeo exigiria essas anotações.
