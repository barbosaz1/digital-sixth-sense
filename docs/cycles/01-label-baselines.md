# Ciclo 1 — Dados, protocolo e baselines sem visão (passos B, C, D)

Lição (passo A): `docs/lessons/01-epic-kitchens-and-protocol.md`. Todo o código deste ciclo foi escrito pela IA.

## C. Como o código funciona

### Arquitetura
```
data/raw/epic100_annotations/*.csv ─┐
data/raw/rulstm_ek100/*.csv ────────┤
                                    ▼
src/dss/data/epic100.py   load_segments() ─► build_anticipation_samples() ─► split_by_video()
                                    │                     │
                                    ▼                     ▼
src/dss/baselines/frequency.py   PriorBaseline       MarkovBaseline (contagens A×A)
                                    │                     │
                                    └──────► probabilidades (N, A) ◄──┘
                                                   ▼
src/dss/eval/metrics.py   marginalize() → verbos (N,97) e nomes (N,300) → MCR@5 / top-5
                                                   ▼
scripts/run_label_baselines.py → results/cycle1_label_baselines_tau1.json
```

### Fluxo de execução, com os formatos reais
1. `load_segments("train")` junta o CSV oficial (tempos, verbo, nome) com o CSV do RU-LSTM (id da
   ação) pela coluna `narration_id`. Se faltar algum segmento na junção, dá erro
   (`validate="one_to_one"`). O RU-LSTM usa frames a 30 fps e o oficial a ~60 fps, por isso os
   **tempos** vêm do oficial, convertidos em segundos por `parse_timestamp` ("00:00:04.37" → 4.37).
   Resultado: DataFrame com 67.217 linhas (treino) e 9.668 (validação).
2. `build_anticipation_samples(segments, tau_a=1.0)`, por vídeo:
   - ordena os inícios: `sorted_starts` com forma (n_vídeo,)
   - `t_obs = start - 1.0`
   - `pos = searchsorted(sorted_starts, t_obs, side="right") - 1` → índice do último início ≤ t_obs
     (pesquisa binária, O(log n) por segmento)
   - `prev_action = actions[pos]`, ou −1 se `pos < 0`
   - τ_a = 0 é recusado, porque faria com que um segmento fosse o seu próprio contexto (fuga do rótulo).
3. `MarkovBaseline.fit(prev, next)`: o par (i, j) é codificado como `i*A + j` e um único
   `np.bincount` conta tudo → matriz de contagens (3806 × 3806) em float32 = 58 MB.
4. `predict_proba(prev)` funciona por blocos de 4096 linhas (cada bloco 4096 × 3806 × 4 B = 62 MB),
   para não criar de uma vez a matriz (9668 × 3806) de cada passo intermédio.
5. `marginalize(P, action_verb, 97)` = `P @ one_hot` com `one_hot` de forma (3806, 97). Cada
   coluna soma as probabilidades das ações desse verbo.
6. `topk_hits` usa `argpartition` (O(C) por linha) em vez de ordenar tudo (O(C log C)).
   `mean_class_topk_recall` usa `bincount` para somar acertos e contagens por classe.

### Decisões de design
- **Tempos do CSV oficial, ids de ação do RU-LSTM:** é o vocabulário de 3806 ações usado pela
  literatura, por isso os números são comparáveis.
- **A afinação nunca vê a validação oficial:** α foi escolhido em 10% dos **vídeos** de treino.
- **Regra de escolha definida antes de ver os resultados:** maior MCR@5 de ações; em caso de
  empate, menor NLL.
- **Controlo negativo:** o mesmo modelo com o contexto baralhado entre exemplos. Serve para
  apanhar erros de fuga de informação no código.

### Casos em que pode falhar / limitações
- **O Markov usa a ação anterior VERDADEIRA (das anotações).** Um sistema real tem de a
  *reconhecer* a partir do vídeo, e vai errar. Por isso este baseline é um **limite superior do
  "contexto perfeito"**, não um sistema que se possa usar assim.
- 3,8% das ações da validação nunca aparecem no treino: nenhum modelo de contagens as consegue
  pôr no top-5 por mérito próprio.
- Os empates no top-5 (transições nunca vistas têm todas a mesma probabilidade) são desfeitos
  pela ordem de `argpartition`. É determinístico, mas arbitrário.

## D. Execução e verificação [VERIFIED]

Comandos executados:
```bash
.venv/bin/python -m pytest                       # 13 passed in 0.44s
.venv/bin/python scripts/run_label_baselines.py  # 30 s, ~0,97 GB de RAM no pico
```

### Estatísticas do dataset (medidas)
| | valor |
|---|---|
| Segmentos treino / validação | 67.217 / 9.668 |
| Vídeos treino / validação · participantes no treino | 495 / 138 · 32 |
| Ações distintas no treino (de 3806) | 3.568 |
| Ações da validação nunca vistas no treino | 3,8% |
| Segmentos que começam antes de o anterior acabar (sobreposição) | 28,5% |
| Tempo entre inícios consecutivos: p10 / mediana / p90 / p99 | 0,70 / 2,11 / 8,39 / 29,0 s |
| Exemplos da validação sem ação anterior | 1,6% |
| Peso das 10 ações mais frequentes no treino | 15,8% |

### Afinação (10% dos vídeos de treino)
| suavização | α | MCR@5 ação | NLL |
|---|---|---|---|
| laplace | 0,001 / 0,01 / 0,1 / 1 | 13,56 (igual para todos) | 6,47 / **6,07** / 6,31 / 7,11 |
| prior | 0,3 … 30 | 12,90 | 7,14 → 5,90 |
| prior | 100 | 10,47 | **5,86** |

Escolhido: Laplace, α = 0,01.

**Lição desta tabela:** o top-k só depende da **ordem** das probabilidades, e com Laplace α nunca
muda a ordem dentro de uma linha. Por isso o MCR é igual para todos os α. A NLL depende dos
**valores**, e aí α conta muito. As métricas de ranking e as de probabilidade podem discordar (o
melhor NLL é o pior MCR). Isto vai ser central na Fase 4 (calibração).

Atenção: o MCR de **verbos** muda com α (19,8 com α = 0,001 contra 17,6 com α = 0,01). Isto
acontece porque o verbo se obtém **somando** probabilidades de ações, e a soma depende dos valores,
não só da ordem.

### Resultados na validação oficial (τ_a = 1 s), mean top-5 recall (%)
| Modelo | Verbo | Nome | Ação | Ação (unseen) | Ação (tail) |
|---|---|---|---|---|---|
| Prior (frequência) | 6,4 | 2,4 | 0,4 | 1,7 | 0,0 |
| Markov com contexto baralhado (controlo) | 6,3 | 2,5 | 0,4 | 1,1 | 0,1 |
| **Markov (ação anterior verdadeira)** | **17,6** | **30,8** | **14,0** | 15,3 | 10,6 |
| RU-LSTM (literatura: RGB+flow+obj, vídeo) | 27,8 | 30,8 | 14,0 | – | – |

Fonte do RU-LSTM: 27,76 / 30,76 / 14,04, tal como reportado em
[arXiv 2306.16682](https://arxiv.org/pdf/2306.16682) [FROM LITERATURE]. O excerto não diz se é
validação ou teste, e outro artigo ([arXiv 2204.02587](https://arxiv.org/pdf/2204.02587)) dá
números diferentes para outras configurações. **Confirmar no PDF antes de citar.**

### O que isto quer dizer
1. **O controlo confirma que não há fuga de informação:** com o contexto baralhado, o Markov cai
   para o nível do prior. O ganho vem mesmo da sequência de ações.
2. **Resultado importante [VERIFIED, mas com uma ressalva enorme]:** sem ver um único pixel,
   só com a ação anterior verdadeira, o Markov **iguala o RU-LSTM em nomes e ações** (30,8 / 14,0)
   e fica muito abaixo em verbos (17,6 contra 27,8).
   - Os **nomes** (que objeto) são muito previsíveis pela sequência: depois de pegar na faca,
     corta-se *com a faca*.
   - Os **verbos** (que movimento) precisam de informação visual: a pose das mãos, o movimento.
3. **Ressalva:** o Markov recebe a ação anterior *de graça*. Isto não prova que o RU-LSTM é fraco.
   Mostra que **grande parte da antecipação é, na prática, reconhecer bem o presente**.

### Hipótese nova para a Fase 3 [HYPOTHESIS]
Fatorizar a antecipação em **reconhecer o presente** e depois **aplicar a transição**:
$$P(a_{t+\tau}\mid \text{vídeo}) = \sum_{i} P(a_{t+\tau}\mid a_{\text{prev}}=i)\; P(a_{\text{prev}}=i \mid \text{vídeo})$$
e combinar isto com um modelo de vídeo direto. Previsão testável: ganhos sobretudo nos **nomes**,
e o modelo de vídeo a fornecer os **verbos**.
