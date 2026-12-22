# Registo de aprendizagem

Regra (desde 2026-12-20): não há perguntas de avaliação durante o projeto. Há um único exame
final, secreto, com tempo limite e nota de 0 a 200 (ver `docs/PROMPT.md`, secção 4b). Este
ficheiro regista o que foi ensinado, mas nunca o conteúdo do exame.

Ponto de partida declarado: já usou scikit-learn (regressão, classificação, K-Means, métricas).

## Conceitos ensinados

| Data | Fase | Conceito | Onde aparece no código |
|---|---|---|---|
| 2026-12-19 | 0 | Reconhecimento vs antecipação | ainda sem código |
| 2026-12-19 | 0 | Janela de observação e tempo de antecipação τ_a | ainda sem código |
| 2026-12-19 | 0 | Futuro multimodal, top-k recall, mean class recall | ainda sem código |
| 2026-12-19 | 0 | Calibração e conformal prediction (só a intuição) | ainda sem código |
| 2026-12-20 | 1 | EPIC-KITCHENS-100, verbo/nome/ação, protocolo τ_a = 1 s, MCR@5 | `src/dss/data/epic100.py`, `src/dss/eval/metrics.py` |
| 2026-12-20 | 1 | Fugas de informação; divisão de afinação por vídeo | `epic100.split_by_video`, teste τ_a = 0 |
| 2026-12-20 | 1 | Prior de frequência, cadeia de Markov, suavização de Laplace, backoff, controlo baralhado | `src/dss/baselines/frequency.py` |
| 2026-12-20 | 2 | Features congeladas (RGB, flow, objetos), amostragem ancorada sem olhar para o futuro, LMDB | `src/dss/data/features.py`, `grid.py` |
| 2026-12-20 | 2 | Redes neuronais mínimas: camadas, perda, gradiente, AdamW, dropout | `src/dss/models/anticipation.py` |
| 2026-12-20 | 2 | Atenção, máscara causal, transformer multi-horizonte | `AnticipationTransformer` |
| 2026-12-20 | 2 | Fusão de modalidades e modality dropout; cauda longa e logit adjustment; perda multi-tarefa | `AnticipationTransformer.fuse`, `scripts/train_anticipation.py` |
| 2026-12-20 | 2 | Reconhecer-depois-transitar: p(próx.) = Σ p(próx. \| presente)·p(presente), mistura vs produto de especialistas | `scripts/fuse_context.py` |
| 2026-12-20 | 3 | Conformal prediction (split), permutabilidade, LAC e APS, cobertura marginal vs por grupo | `src/dss/uncertainty/conformal.py` |
| 2026-12-20 | 3 | Adaptive Conformal Inference (o "passo 5": validar e recalibrar online) | `conformal.adaptive_conformal` |
| 2026-12-20 | 3 | Tempo até ao evento, censura à direita, classificação ordinal, CQR, AUROC e Brier | `src/dss/models/when.py`, `scripts/train_when.py` |
| 2026-12-20 | 4 | Previsão causal em streaming, ACI com feedback atrasado, previsões correlacionadas | `scripts/export_demo.py`, `demo/index.html` |
| 2026-12-20 | 4 | Pesquisa aleatória vs grelha, escolher na afinação, ensembles (média de log-probabilidades) | `scripts/hparam_search.py`, `scripts/ensemble_preds.py` |
| 2026-12-20 | 4 | Deteção de vocabulário aberto (OWLv2), NMS, filtro temporal | `scripts/detect_objects.py` |
| 2026-12-20 | 4 | Supervisão fraca e MIL, modelos causais (TCN), alarme conformal por janelas, viés de cena | `src/dss/surveillance/`, `scripts/analyze_ucf.py` |
| 2026-12-20 | 4 | Do modelo ao operador: tempo causal na interface, limiar por período, mostrar limites | `demo/cctv.html` |
| 2026-12-20 | 4 | Diferença treino/produção, validar features, streaming causal = vídeo inteiro, modelo de ameaça de uma app de câmaras | `src/dss/app/`, `scripts/validate_app_features.py` |
| 2026-12-22 | 4 | Generalização entre conjuntos, zero-shot com CLIP, aprender só a correção, treinar menos, variância entre sementes, um teste gasta-se | `src/dss/surveillance/model.py`, `scripts/final_eval.py` |

## Perguntas que fiz / temas pouco claros
- (nenhuma ainda; o utilizador ainda não leu as lições 02–14)

## Exame final
- Por fazer.
