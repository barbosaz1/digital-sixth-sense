# Ciclo 6 — O "quando": tempo até à próxima ação (passos B, C, D)

Lição: `docs/lessons/06-when-time-to-event.md`. Código escrito pela IA. Números: `docs/RESULTS.md`.

## B. O que foi implementado
- `src/dss/data/grid.py`: a grelha de 4 fps sobre os vídeos inteiros (1.265.484 linhas por
  modalidade) e `build_when_samples`, que cria uma amostra por segundo de vídeo.
- `src/dss/models/when.py`: o modelo "o quê + quando" (`WhenWhatModel`) e a conversão de
  probabilidades por intervalo de tempo em quantis (`bin_quantiles`).
- `scripts/train_when.py`: treino, intervalos CQR, ciclo online (ACI), iminência e a previsão
  da próxima ação a qualquer instante.

## C. Como o código funciona
1. **Amostras.** Em cada segundo t de um vídeo (a partir do passo 14 da grelha, para haver 3,5 s
   de história), o alvo é Δ = tempo até ao **próximo início de ação estritamente depois de t**.
   Se Δ ≥ 8 s, a amostra fica **censurada**: sabemos só que Δ ≥ 8 (28% das amostras).
2. **Entrada.** As 14 linhas da grelha de k−13 até k (3,5 s até agora). Indexa-se a grelha, que
   está toda na GPU em float16, com `rows[:, None] + WINDOW`. Não há cópias nem DataLoader.
3. **Modelo.** O mesmo transformer causal do ciclo 3 (`encode`). Do último passo saem duas
   cabeças: `head_time` com 33 classes (32 intervalos de 0,25 s, mais "≥ 8 s") e `head_action`
   (a próxima ação).
4. **Perda.** CE(tempo) + 0,5·CE(ação). A censura entra de forma natural: uma amostra censurada
   tem como alvo a classe "≥ 8 s", e isso é exatamente o que sabemos. As amostras sem próxima
   ação não contam para a perda da ação (`ignore_index=-1`).
5. **Seleção.** A época escolhida é a de menor NLL do tempo nos vídeos de afinação.
6. **Quantis.** `bin_quantiles` acumula as probabilidades (CDF) e interpola dentro do
   intervalo. Se o quantil cair na classe "≥ 8 s", o limite superior fica **aberto** (+∞).
7. **CQR.** A pontuação é E = max(lo − y, y − hi). Com o quantil q̂ dos E de calibração, o
   intervalo é [lo − q̂, hi + q̂]. A calibração usa metade dos vídeos da validação e o teste a
   outra metade, em 20 divisões.
8. **Baselines sem visão:**
   - *marginal*: os mesmos quantis para todos (a distribuição global de Δ);
   - *elapsed oracle*: quantis condicionados ao tempo desde o último início **verdadeiro**
     (um modelo de renovação; usa as anotações, por isso é um oráculo).
   Os dois passam pelo mesmo CQR, por isso a comparação é justa.
9. **Ciclo online.** Calibra nos vídeos de afinação (participantes do treino) e percorre a
   validação por vídeo e por ordem temporal. A calibração estática é comparada com o ACI
   (γ = 0,005).
10. **Iminência.** "Começa uma ação nos próximos 1 s (2 s)?" O score do modelo é a soma das
    primeiras 4 (8) classes de tempo. Mede-se o AUROC, calculado com ranks (Mann-Whitney), e o
    Brier.

### Decisões
- **Classificação ordinal em vez de regressão:** dá uma distribuição inteira (multimodal se
  preciso), e a censura cabe sem perdas especiais. A alternativa (Cox, DeepHit) fica para trabalho
  futuro.
- **Horizonte de 8 s:** a mediana entre inícios é 2,1 s. A 8 s, 72% das amostras ainda têm alvo
  exato.
- **CQR com limite superior aberto:** sem isto, as amostras censuradas nunca ficariam cobertas.

### Casos em que pode falhar
- Ações sobrepostas (28,5%): o "próximo início" pode chegar a meio de outra ação, e o vídeo não
  mostra nenhuma mudança.
- A grelha só tem 4 fps, por isso o modelo nunca distingue diferenças abaixo de 0,25 s.

## D. Leitura dos resultados (honesta)
1. **Cobertura:** todos os métodos atingem o alvo (é a garantia do CQR). A questão é a
   **largura**.
2. **Largura:** o modelo de vídeo dá intervalos só um pouco mais estreitos do que o marginal
   (modelo de objetos: 7,37 vs 7,49 s a 90%; 6,53 vs 6,95 s a 80%). A 90%, um intervalo de
   ~7,4 s numa janela de 8 s quase não informa. **O "quando" exato é difícil.**
3. **Onde o vídeo ajuda:** a ordenar. Em "começa algo no próximo segundo?" o AUROC do vídeo é
   0,659, contra 0,608 do oráculo de tempo decorrido. O vídeo também tem o melhor Brier.
4. **MAE da mediana:** o marginal ganha (1,82 vs 1,94 s). A mediana marginal fica perto do
   centro da massa, e a métrica (só em amostras não censuradas) favorece isso. É um aviso: uma
   métrica de ponto pode contradizer as métricas de distribuição.
5. **Online:** a calibração estática sobrecobre (0,922); o ACI corrige para 0,901 e estreita os
   intervalos (7,49 → 7,27 s). É o mesmo padrão do conformal "o quê".
6. **Modelo completo (rgb + flow + objetos):**
   - Ordenar a iminência melhora bastante: AUROC 0,728 a 1 s (0,737 a 2 s), contra 0,608
     (0,622) do oráculo de tempo decorrido. O Brier também é o melhor (0,140 contra 0,154).
   - Os intervalos estreitam: a 80%, 5,96 s contra 6,95 s do marginal (−14%); a 90%, 6,97 contra
     7,49 s. Continuam largos.
   - A próxima ação a qualquer instante: MCR@5 9,4, contra 7,1 com objetos.
   - O MAE da mediana continua pior do que o marginal (2,06 contra 1,82 s), pelo mesmo motivo do
     ponto 4.
   - **Sobreajuste:** o NLL do tempo na afinação é mínimo na época 2 e sobe depois, enquanto a
     perda de treino continua a descer. A seleção por época apanha o melhor ponto, mas um modelo
     mais regularizado (mais dropout, menos épocas, ou a cabeça do tempo treinada à parte) é um
     ganho provável.

## Próximo passo de investigação
- Intervalos *condicionais à iminência*: largura pequena quando o modelo está confiante e larga
  quando não está (CQR por grupos, ou conformal local).
- Features a mais fps para o "quando" de curto prazo (abaixo de 1 s).
