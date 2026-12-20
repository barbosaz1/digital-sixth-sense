# Ciclo 8 — Pesquisa de hiperparâmetros e ensemble (issue #1)

Lição: `docs/lessons/08-search-and-ensembles.md`. Código escrito pela IA. Pedido do utilizador: o
modelo "o mais accurate possível". Regra mantida: **todas as escolhas na divisão de afinação**; a
validação oficial só é lida no fim.

## Como correr
```bash
.venv/bin/python scripts/hparam_search.py --n 12                       # ~2 h, results/cycle8_hparam_search.json
for s in 1 2 3 4; do .venv/bin/python scripts/train_anticipation.py --modalities rgb flow obj --tag hp08 --seed $s \
  --d-model 256 --layers 2 --dropout 0.4 --input-dropout 0.5 --lr 0.0003 --epochs 60 --label-smoothing 0.2 --wd 0.1; done
.venv/bin/python scripts/ensemble_preds.py --inputs hp08:0 hp08:1 hp08:2 hp08:3 hp08:4 --out ens_hp08x5
.venv/bin/python scripts/fuse_context.py --tag ens_hp08x5 --seed 0
```

## B. O que foi implementado
- `scripts/hparam_search.py`: pesquisa aleatória de 12 configurações (a 0 é o modelo do ciclo 3 com
  80 épocas). Critério único: ação MCR@5 com logit adjustment na afinação.
- `scripts/ensemble_preds.py`: média das log-probabilidades de vários modelos, gravada como um novo
  ficheiro de previsões (a fusão e o conformal funcionam sem mudanças).
- `scripts/summarize_results.py`: esconde as runs da pesquisa (`hp*`) menos a escolhida, e ganha uma
  tabela da pesquisa.

## C. Pesquisa (seed 0, ação MCR@5 na afinação)
A melhor foi **hp08**: d = 256, 2 camadas, dropout 0,4, input dropout 0,5, lr 3e-4, 60 épocas,
label smoothing 0,2, weight decay 0,1. É o modelo do ciclo 3 com **mais regularização e uma taxa de
aprendizagem mais baixa**. Os modelos maiores (d = 512, 4 camadas) não ajudaram: com ~67 mil exemplos
de treino, o limite é o sobreajuste, não a capacidade. Tabela completa em `docs/RESULTS.md`.

## D. Resultados na validação (depois da fusão do ciclo 4, MCR@5)
| Modelo | escolha (afinação, ação) | verbo | nome | ação | ação unseen | ação tail |
|---|---|---|---|---|---|---|
| Ciclo 3, 1 modelo (média de 3 seeds) | 22,3 | 39,1 ± 1,6 | 37,8 ± 0,2 | 17,0 ± 0,0 | 12,9 | 16,1 |
| hp08, 1 modelo (média de 5 seeds) | 22,8 | 39,2 ± 1,1 | 37,6 ± 0,8 | 17,2 ± 0,3 | 13,3 | 16,2 |
| Ensemble ciclo 3 × 3 | 23,2 | 39,3 | 38,7 | 17,5 | 13,3 | 16,4 |
| **Ensemble hp08 × 5 (escolhido)** | **23,5** | **40,9** | **38,7** | **17,4** | **13,9** | **16,4** |
| Ensemble dos 8 | 23,3 | 39,4 | 38,9 | 17,7 | 13,7 | 16,7 |
| RU-LSTM (referência do ciclo 3) | — | 27,8 | 30,8 | 14,0 | — | — |

## E. Leitura
- **A pesquisa quase não mudou nada.** hp08 ganha 0,5 pontos na afinação, mas na validação o ganho de
  um modelo só é +0,2 na ação (17,2 vs 17,0), dentro do ruído entre seeds. A configuração do ciclo 3
  já estava perto do melhor para esta arquitetura e estas features.
- **O ensemble é o que ajuda:** em relação a um modelo só do ciclo 3, +0,4 na ação (17,0 → 17,4),
  +1,8 no verbo, +0,9 no nome e +1,0 nas ações nunca vistas (unseen). É o ganho típico de juntar
  modelos que erram em sítios diferentes.
- **Escolha honesta:** o ensemble dos 8 teria a melhor ação na validação (17,7), mas a afinação
  escolheu o hp08 × 5 (23,5 vs 23,3). Ficamos com o que a afinação escolheu. As diferenças entre os
  três ensembles (0,2–0,3) estão dentro do ruído.
- **Custo:** 5 modelos = 5× o tempo de treino e de inferência. Não medi o tempo de inferência por
  previsão; fica por medir antes de usar o ensemble ao vivo.

## F. O que daria mais (e porque não está aqui)
- **Melhores features** (issue #5, Omnivore/Swin do AFFT): os melhores resultados publicados no EK-100
  vêm sobretudo de features mais fortes. Bloqueado: o servidor do KIT não responde.
- **Caixas de objetos como entrada** (ciclo 9): exigiria correr o detetor em ~100 h de vídeo.
