# Resultados (gerado automaticamente por `scripts/summarize_results.py`)

Todos os números vêm de `results/*.json`, produzidos pelos scripts na máquina do utilizador [VERIFIED]. EK-100 validação oficial, τ_a = 1 s, mean top-5 recall (%), salvo indicação.

## Antecipação ("o quê", protocolo oficial)

| Modelo | Verbo | Nome | Ação | Ação unseen | Ação tail | seeds |
|---|---|---|---|---|---|---|
| Prior (sem visão) | 6.4 | 2.4 | 0.4 | 1.7 | 0.0 | – |
| Markov, ação anterior verdadeira (oráculo, sem visão) | 17.6 | 30.8 | 14.0 | 15.3 | 10.6 | – |
| Markov com contexto baralhado (controlo) | 6.3 | 2.5 | 0.4 | 1.1 | 0.1 | – |
| Transformer causal [flow] + logit adj. (verbo/nome das cabeças próprias) | 24.2 | 20.1 | 8.2 | 8.5 | 7.0 | 1 |
| Transformer causal [hp08] + logit adj. (verbo/nome das cabeças próprias) | 22.0 ± 5.2 | 34.7 ± 1.3 | 16.8 ± 0.3 | 13.1 ± 0.9 | 16.0 ± 0.5 | 5 |
| Transformer causal [obj] + logit adj. (verbo/nome das cabeças próprias) | 22.2 | 30.0 | 10.6 | 10.6 | 9.4 | 1 |
| Transformer causal [rgb] + logit adj. (verbo/nome das cabeças próprias) | 25.9 | 31.9 | 14.3 | 10.3 | 13.7 | 1 |
| Transformer causal [rgb_flow_obj] + logit adj. (verbo/nome das cabeças próprias) | 31.7 ± 0.8 | 36.8 ± 0.4 | 16.5 ± 0.2 | 13.0 ± 1.0 | 15.6 ± 0.4 | 3 |
| Transformer causal [rgb_obj] + logit adj. (verbo/nome das cabeças próprias) | 30.5 | 36.0 | 16.5 | 12.9 | 15.3 | 1 |
| [ens_all8] direto (verbo/nome = soma das ações) | 40.5 | 39.0 | 17.3 | 14.1 | 16.5 | 1 |
| [ens_all8] **+ reconhecer-depois-transitar (fusão)** | 39.4 | 38.9 | 17.7 | 13.7 | 16.7 | 1 |
| [ens_base3] direto (verbo/nome = soma das ações) | 35.8 | 37.7 | 16.8 | 14.6 | 15.3 | 1 |
| [ens_base3] **+ reconhecer-depois-transitar (fusão)** | 39.3 | 38.7 | 17.5 | 13.3 | 16.4 | 1 |
| [ens_hp08x5] direto (verbo/nome = soma das ações) | 40.2 | 39.1 | 17.5 | 13.7 | 16.6 | 1 |
| [ens_hp08x5] **+ reconhecer-depois-transitar (fusão)** | 40.9 | 38.7 | 17.4 | 13.9 | 16.4 | 1 |
| [flow] direto (verbo/nome = soma das ações) | 26.5 | 21.1 | 8.2 | 8.5 | 7.0 | 1 |
| [flow] **+ reconhecer-depois-transitar (fusão)** | 26.5 | 20.3 | 7.9 | 8.7 | 6.8 | 1 |
| [hp08] direto (verbo/nome = soma das ações) | 38.9 ± 1.8 | 37.7 ± 0.4 | 16.8 ± 0.3 | 13.1 ± 0.9 | 16.0 ± 0.5 | 5 |
| [hp08] **+ reconhecer-depois-transitar (fusão)** | 39.2 ± 0.9 | 37.6 ± 0.7 | 17.2 ± 0.3 | 13.3 ± 0.5 | 16.2 ± 0.3 | 5 |
| [obj] direto (verbo/nome = soma das ações) | 22.5 | 29.6 | 10.6 | 10.6 | 9.4 | 1 |
| [obj] **+ reconhecer-depois-transitar (fusão)** | 21.7 | 29.7 | 10.9 | 11.6 | 9.1 | 1 |
| [rgb] direto (verbo/nome = soma das ações) | 37.6 | 34.3 | 14.3 | 10.3 | 13.7 | 1 |
| [rgb] **+ reconhecer-depois-transitar (fusão)** | 36.2 | 33.4 | 14.4 | 11.0 | 13.4 | 1 |
| [rgb_flow_obj] direto (verbo/nome = soma das ações) | 37.9 ± 2.2 | 37.6 ± 0.5 | 16.5 ± 0.2 | 13.0 ± 1.0 | 15.6 ± 0.4 | 3 |
| [rgb_flow_obj] **+ reconhecer-depois-transitar (fusão)** | 39.1 ± 1.3 | 37.8 ± 0.2 | 17.0 ± 0.0 | 12.9 ± 0.3 | 16.1 ± 0.0 | 3 |
| [rgb_obj] direto (verbo/nome = soma das ações) | 34.2 | 36.8 | 16.5 | 12.9 | 15.3 | 1 |
| [rgb_obj] **+ reconhecer-depois-transitar (fusão)** | 38.5 | 38.1 | 16.7 | 12.0 | 15.9 | 1 |
| RU-LSTM (literatura, arXiv 2306.16682) | 27.8 | 30.8 | 14.0 | – | – | – |

Nota: as linhas "cabeças próprias" usam as saídas de verbo e nome do modelo. As linhas "direto" e "fusão" obtêm verbo e nome somando as probabilidades das ações (como o RU-LSTM). As ações são iguais nas duas; a soma dá verbos bastante melhores. Os hiperparâmetros (época, τ, λ) foram escolhidos nos vídeos de afinação, nunca na validação.

Fusão [ens_all8] seed 0: melhor = poe, λ = 0.2, τ = 0.75; reconhecimento do contexto na validação: top-1 26.8%, top-5 49.7%.

Fusão [ens_base3] seed 0: melhor = poe, λ = 0.2, τ = 0.75; reconhecimento do contexto na validação: top-1 26.9%, top-5 49.6%.

Fusão [ens_hp08x5] seed 0: melhor = poe, λ = 0.1, τ = 0.75; reconhecimento do contexto na validação: top-1 26.8%, top-5 49.6%.

Fusão [flow] seed 0: melhor = poe, λ = 0.6, τ = 0.75; reconhecimento do contexto na validação: top-1 18.6%, top-5 37.2%.

Fusão [hp08] seed 0: melhor = poe, λ = 0.3, τ = 0.75; reconhecimento do contexto na validação: top-1 26.0%, top-5 48.3%.

Fusão [obj] seed 0: melhor = poe, λ = 0.3, τ = 0.5; reconhecimento do contexto na validação: top-1 14.9%, top-5 36.3%.

Fusão [rgb] seed 0: melhor = poe, λ = 0.4, τ = 0.75; reconhecimento do contexto na validação: top-1 22.1%, top-5 43.7%.

Fusão [rgb_flow_obj] seed 0: melhor = poe, λ = 0.3, τ = 0.75; reconhecimento do contexto na validação: top-1 25.9%, top-5 48.0%.

Fusão [rgb_obj] seed 0: melhor = poe, λ = 0.2, τ = 0.75; reconhecimento do contexto na validação: top-1 24.6%, top-5 46.9%.

## Curva de horizonte (RQ2): ação MCR@5 vs τ_a (seed 0)

| Modelo | 0.25 s | 0.5 s | 1.0 s | 1.5 s | 2.0 s | 2.5 s | 3.0 s | 3.5 s |
|---|---|---|---|---|---|---|---|---|
| flow | 8.8 | 8.7 | 8.2 | 7.5 | 6.4 | 5.6 | 4.5 | 3.2 |
| hp08 | 18.0 | 17.7 | 16.4 | 15.6 | 13.9 | 12.7 | 11.5 | 10.0 |
| obj | 11.4 | 11.4 | 10.6 | 9.7 | 9.3 | 7.8 | 7.1 | 6.1 |
| rgb | 15.7 | 15.0 | 14.3 | 13.2 | 11.8 | 10.4 | 9.8 | 8.7 |
| rgb_flow_obj | 18.1 | 17.5 | 16.8 | 15.2 | 13.9 | 12.5 | 11.5 | 10.2 |
| rgb_obj | 18.4 | 17.5 | 16.5 | 15.5 | 14.2 | 12.9 | 11.3 | 10.0 |

## Pesquisa de hiperparâmetros (ciclo 8, seed 0)

Escolha só pela ação MCR@5 (com logit adjustment) nos vídeos de afinação. A validação fica ao lado para leitura, nunca para escolher.

| Run | d | camadas | dropout | input drop. | lr | épocas | smoothing | wd | afinação ação | val verbo | val nome | val ação |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hp08 ★ | 256 | 2 | 0.4 | 0.5 | 0.0003 | 60 | 0.2 | 0.1 | 22.1 | 32.3 | 37.2 | 16.4 |
| hp11 | 512 | 2 | 0.3 | 0.3 | 0.0003 | 60 | 0.1 | 0.1 | 21.4 | 32.9 | 36.1 | 16.1 |
| hp00 | 256 | 2 | 0.3 | 0.5 | 0.0005 | 80 | 0.1 | 0.05 | 21.1 | 31.3 | 36.3 | 15.8 |
| hp04 | 512 | 2 | 0.4 | 0.5 | 0.0005 | 60 | 0.2 | 0.1 | 21.0 | 32.0 | 36.0 | 16.4 |
| hp09 | 256 | 3 | 0.4 | 0.5 | 0.0008 | 60 | 0.2 | 0.05 | 21.0 | 20.7 | 32.6 | 16.5 |
| hp07 | 384 | 2 | 0.4 | 0.5 | 0.0008 | 60 | 0.1 | 0.05 | 20.8 | 30.7 | 35.1 | 15.4 |
| hp10 | 512 | 4 | 0.4 | 0.5 | 0.0005 | 60 | 0.2 | 0.1 | 20.5 | 29.6 | 36.8 | 15.7 |
| hp03 | 256 | 4 | 0.3 | 0.6 | 0.0008 | 60 | 0.2 | 0.05 | 20.4 | 31.2 | 37.0 | 15.2 |
| hp02 | 384 | 3 | 0.4 | 0.3 | 0.0008 | 60 | 0.2 | 0.05 | 20.1 | 21.3 | 33.4 | 15.6 |
| hp01 | 384 | 3 | 0.2 | 0.5 | 0.0008 | 80 | 0.2 | 0.1 | 19.9 | 33.1 | 34.8 | 15.8 |
| hp06 | 256 | 4 | 0.2 | 0.3 | 0.0008 | 80 | 0.1 | 0.1 | 19.7 | 28.3 | 33.4 | 15.4 |
| hp05 | 384 | 4 | 0.4 | 0.3 | 0.0008 | 80 | 0.2 | 0.1 | 19.2 | 20.5 | 30.8 | 15.2 |

## Conformal "o quê" [obj] — calibração permutável (20 divisões por vídeo)

| Nível | Método | alvo | cobertura | tamanho médio | cobertura unseen | cobertura tail |
|---|---|---|---|---|---|---|
| verb | LAC | 90% | 0.900 ± 0.013 | 11.9 | 0.919 | 0.505 |
| verb | LAC | 80% | 0.803 ± 0.018 | 6.5 | 0.801 | 0.276 |
| verb | APS | 90% | 0.903 ± 0.015 | 12.4 | 0.920 | 0.539 |
| verb | APS | 80% | 0.799 ± 0.017 | 6.8 | 0.802 | 0.294 |
| noun | LAC | 90% | 0.901 ± 0.015 | 54.4 | 0.897 | 0.613 |
| noun | LAC | 80% | 0.800 ± 0.025 | 27.5 | 0.796 | 0.402 |
| noun | APS | 90% | 0.899 ± 0.015 | 54.8 | 0.896 | 0.625 |
| noun | APS | 80% | 0.800 ± 0.017 | 29.6 | 0.789 | 0.444 |
| action | LAC | 90% | 0.893 ± 0.018 | 787.1 | 0.892 | 0.717 |
| action | LAC | 80% | 0.803 ± 0.031 | 218.8 | 0.779 | 0.528 |
| action | APS | 90% | 0.893 ± 0.016 | 794.5 | 0.888 | 0.714 |
| action | APS | 80% | 0.806 ± 0.023 | 248.1 | 0.779 | 0.549 |

### Ciclo de validação online [obj] (calibrado nos participantes do treino → validação em ordem temporal)

| Nível | alvo | estático: cobertura / tamanho | ACI γ=0.005 + atualização: cobertura / tamanho | ACI γ=0.02 fixo: cobertura / tamanho |
|---|---|---|---|---|
| verb | 90% | 0.934 / 16.4 | 0.901 / 12.8 | 0.900 / 13.4 |
| verb | 80% | 0.836 / 7.7 | 0.801 / 6.8 | 0.800 / 7.4 |
| noun | 90% | 0.932 / 71.5 | 0.900 / 56.0 | 0.900 / 60.0 |
| noun | 80% | 0.826 / 32.1 | 0.800 / 29.5 | 0.800 / 32.2 |
| action | 90% | 0.929 / 1268.5 | 0.900 / 821.6 | 0.900 / 836.1 |
| action | 80% | 0.846 / 364.6 | 0.800 / 302.2 | 0.800 / 340.6 |

## Conformal "o quê" [rgb_flow_obj] — calibração permutável (20 divisões por vídeo)

| Nível | Método | alvo | cobertura | tamanho médio | cobertura unseen | cobertura tail |
|---|---|---|---|---|---|---|
| verb | LAC | 90% | 0.899 ± 0.010 | 9.4 | 0.901 | 0.544 |
| verb | LAC | 80% | 0.804 ± 0.018 | 5.0 | 0.795 | 0.348 |
| verb | APS | 90% | 0.903 ± 0.013 | 10.7 | 0.904 | 0.597 |
| verb | APS | 80% | 0.799 ± 0.011 | 5.8 | 0.787 | 0.393 |
| noun | LAC | 90% | 0.897 ± 0.016 | 40.9 | 0.865 | 0.669 |
| noun | LAC | 80% | 0.797 ± 0.022 | 19.5 | 0.745 | 0.494 |
| noun | APS | 90% | 0.897 ± 0.013 | 47.1 | 0.868 | 0.703 |
| noun | APS | 80% | 0.793 ± 0.015 | 24.3 | 0.755 | 0.554 |
| action | LAC | 90% | 0.893 ± 0.017 | 605.0 | 0.876 | 0.737 |
| action | LAC | 80% | 0.800 ± 0.036 | 145.4 | 0.755 | 0.558 |
| action | APS | 90% | 0.893 ± 0.012 | 662.5 | 0.867 | 0.742 |
| action | APS | 80% | 0.810 ± 0.021 | 239.1 | 0.773 | 0.603 |

### Ciclo de validação online [rgb_flow_obj] (calibrado nos participantes do treino → validação em ordem temporal)

| Nível | alvo | estático: cobertura / tamanho | ACI γ=0.005 + atualização: cobertura / tamanho | ACI γ=0.02 fixo: cobertura / tamanho |
|---|---|---|---|---|
| verb | 90% | 0.918 / 11.0 | 0.900 / 10.0 | 0.900 / 10.6 |
| verb | 80% | 0.821 / 5.5 | 0.801 / 5.4 | 0.800 / 5.9 |
| noun | 90% | 0.865 / 31.0 | 0.899 / 44.3 | 0.900 / 47.9 |
| noun | 80% | 0.732 / 13.3 | 0.798 / 21.8 | 0.800 / 24.6 |
| action | 90% | 0.902 / 645.9 | 0.900 / 606.4 | 0.900 / 661.5 |
| action | 80% | 0.781 / 116.1 | 0.800 / 237.9 | 0.800 / 278.7 |

## "Quando" [obj] — tempo até à próxima ação, intervalos CQR

Amostras a 1 Hz: treino 237475, afinação 29944, validação 47117 (28.0% censuradas a ≥ 8 s). MCR@5 da próxima ação a qualquer instante: 7.1.

| alvo | Modelo | cobertura | largura média (s) | largura se Δ<1 s | largura se Δ>4 s | MAE mediana (s) |
|---|---|---|---|---|---|---|
| 90% | marginal | 0.901 | 7.49 | 7.49 | 7.49 | 1.82 |
| 90% | elapsed_oracle | 0.901 | 7.45 | 7.49 | 7.42 | 2.24 |
| 90% | video_model | 0.900 | 7.37 | 7.38 | 7.36 | 1.94 |
| 90% | online (calibrado no treino): estático → ACI | 0.922 → 0.901 | 7.49 → 7.27 | | | |
| 80% | marginal | 0.799 | 6.95 | 6.95 | 6.95 | 1.82 |
| 80% | elapsed_oracle | 0.799 | 6.87 | 6.96 | 6.79 | 2.24 |
| 80% | video_model | 0.798 | 6.53 | 6.32 | 6.65 | 1.94 |
| 80% | online (calibrado no treino): estático → ACI | 0.839 → 0.801 | 6.79 → 6.36 | | | |

**Iminência** — "começa uma ação nos próximos X s?" (AUROC: 0,5 = acaso; Brier: menor é melhor)

| X | taxa de positivos | AUROC vídeo | AUROC tempo decorrido (oráculo) | Brier vídeo | Brier oráculo | Brier marginal |
|---|---|---|---|---|---|---|
| 1.0 s | 0.193 | 0.659 | 0.608 | 0.1511 | 0.1541 | 0.1575 |
| 2.0 s | 0.346 | 0.673 | 0.622 | 0.2119 | 0.2185 | 0.2286 |

## "Quando" [rgb_flow_obj] — tempo até à próxima ação, intervalos CQR

Amostras a 1 Hz: treino 237475, afinação 29944, validação 47117 (28.0% censuradas a ≥ 8 s). MCR@5 da próxima ação a qualquer instante: 9.4.

| alvo | Modelo | cobertura | largura média (s) | largura se Δ<1 s | largura se Δ>4 s | MAE mediana (s) |
|---|---|---|---|---|---|---|
| 90% | marginal | 0.901 | 7.49 | 7.49 | 7.49 | 1.82 |
| 90% | elapsed_oracle | 0.901 | 7.45 | 7.49 | 7.42 | 2.24 |
| 90% | video_model | 0.899 | 6.97 | 6.99 | 6.85 | 2.06 |
| 90% | online (calibrado no treino): estático → ACI | 0.904 → 0.900 | 7.00 → 6.93 | | | |
| 80% | marginal | 0.799 | 6.95 | 6.95 | 6.95 | 1.82 |
| 80% | elapsed_oracle | 0.799 | 6.87 | 6.96 | 6.79 | 2.24 |
| 80% | video_model | 0.795 | 5.96 | 5.79 | 5.91 | 2.06 |
| 80% | online (calibrado no treino): estático → ACI | 0.802 → 0.801 | 6.01 → 5.91 | | | |

**Iminência** — "começa uma ação nos próximos X s?" (AUROC: 0,5 = acaso; Brier: menor é melhor)

| X | taxa de positivos | AUROC vídeo | AUROC tempo decorrido (oráculo) | Brier vídeo | Brier oráculo | Brier marginal |
|---|---|---|---|---|---|---|
| 1.0 s | 0.193 | 0.728 | 0.608 | 0.1400 | 0.1541 | 0.1575 |
| 2.0 s | 0.346 | 0.737 | 0.622 | 0.1919 | 0.2185 | 0.2286 |

