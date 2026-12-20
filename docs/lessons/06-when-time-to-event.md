# Lição 06 — O "quando": tempo até ao próximo evento, com intervalos calibrados

Fase 3/4 · Ciclo 6 · Passo A. É a segunda metade da contribuição (lacuna G2: não encontrámos
intervalos conformais para o tempo até ao evento a partir de vídeo).

## 1. Mudança de pergunta
O protocolo oficial pergunta: "sabendo que uma ação começa daqui a 1 s, qual é?". Um sistema
real não sabe *quando* algo vai começar. Perguntamos então, a qualquer instante t:
- **quando** começa a próxima ação? → Δ(t) segundos
- **qual** vai ser? → a ação
Uma câmara a olhar para a cozinha faz esta pergunta uma vez por segundo.

## 2. Dados: amostras a 1 Hz em todo o vídeo
- Uma grelha de features a 4 fps cobre os vídeos inteiros (1,27 milhões de passos).
- Uma amostra por segundo, a partir de t = 3,5 s (para haver 14 passos de passado).
- Alvo: Δ = (primeiro início **estritamente** depois de t) − t.

## 3. Censura (uma ideia da análise de sobrevivência)
Às vezes a próxima ação está muito longe ou não existe (o vídeo acaba). Cortamos em H = 8 s: se
Δ > 8, só sabemos que **Δ ≥ 8**. Isto chama-se *censura à direita*. Não se pode fingir que
Δ = 8 é um valor exato. Por isso o modelo tem uma classe própria "≥ 8 s", e um intervalo cujo
limite superior é "≥ 8 s" conta como certo para esses casos.

## 4. Modelo: o tempo como classificação ordinal
Partimos [0, 8) em 32 intervalos de 0,25 s, mais 1 intervalo "≥ 8 s", ou seja, 33 classes. A rede
dá uma distribuição $p(b)$ sobre os intervalos. Daí sai a **função de distribuição acumulada**
$F(b) = \sum_{j \le b} p(j)$, e com ela:
- **mediana** (estimativa pontual): o primeiro b com F(b) ≥ 0,5
- **intervalo de 90%:** do quantil 5% ao quantil 95%

Alternativas: regressão direta (com perda L1 ou L2) dá um só número e não lida bem com a censura;
um modelo de *hazard* discreto ($h(b) = P(\Delta \in b \mid \Delta \ge b)$) é equivalente e mais
clássico em sobrevivência. Escolhi a classificação ordinal porque se treina com a mesma
cross-entropy que já conheces e dá a distribuição inteira.

## 5. Conformal para intervalos: CQR
A *Conformalized Quantile Regression* (Romano, Patterson & Candès, NeurIPS 2019) *(memória)*:
1. o modelo dá [lo(x), hi(x)]
2. pontuação na calibração: $E = \max(\text{lo}(x) - y,\ y - \text{hi}(x))$. É negativa se y está
   dentro, e positiva (a distância que falta) se está fora.
3. $\hat q$ = quantil conformal de E
4. intervalo final: $[\text{lo}(x) - \hat q,\ \text{hi}(x) + \hat q]$

A garantia é a mesma da lição 05: cobertura ≥ 1 − α com dados permutáveis. A vantagem sobre um
intervalo fixo é que a **largura adapta-se** ao exemplo: estreita quando o vídeo mostra que algo
está prestes a acontecer, larga quando não há pistas.

## 6. Baselines sem visão (a fasquia, como no ciclo 1)
- **Marginal:** o mesmo intervalo para toda a gente (quantis de Δ no treino).
- **Tempo decorrido (oráculo):** a distribuição de Δ condicionada ao tempo desde o último início
  (anotado). É um modelo de *renovação* clássico. Usa informação das anotações que um sistema real
  não tem, por isso é um teto do "ritmo" da atividade.

**Métricas:** cobertura, largura média do intervalo (em segundos; quanto menor, melhor) e erro
absoluto médio da mediana (nos casos não censurados). Também medimos o "o quê" a qualquer
instante: MCR@5 da próxima ação, sem saber quando começa.
