# Lição 01 — EPIC-KITCHENS-100, o protocolo de antecipação e os primeiros baselines

Fase 1 · Ciclo 1 · Passo A (conceito). Os números marcados [FROM LITERATURE] serão confirmados
nos dados reais no passo D.

## 1. O que vamos construir neste ciclo
Um módulo que lê as anotações do EPIC-KITCHENS-100, constrói os exemplos de antecipação segundo
o protocolo oficial e avalia dois baselines **sem visão nenhuma**:
1. **Prior** — responde sempre com as 5 ações mais frequentes.
2. **Markov** — responde com as ações que costumam vir **a seguir à ação anterior**.

Ainda não há redes neuronais nem vídeo. Vamos medir quanto do futuro já se consegue prever só
com a "gramática" da cozinha. Esse número é a fasquia que a visão tem de bater. Se o modelo de
vídeo não ganhar ao Markov, não está a usar o vídeo.

## 2. O dataset
[FROM LITERATURE] ~100 horas de vídeo na primeira pessoa (câmara na cabeça), 45 cozinhas,
37 participantes, ~90 mil segmentos de ação.

Cada linha das anotações é um **segmento**:

| campo | exemplo | significado |
|---|---|---|
| `video_id` | P01_101 | participante 01, vídeo 101 |
| `start_timestamp` / `stop_timestamp` | 00:00:01.089 / 00:00:01.870 | início e fim da ação |
| `narration` | "open door" | o que a pessoa disse |
| `verb_class` / `noun_class` | 3 / 3 | índices nas listas de 97 verbos e 300 nomes |

**Ação = (verbo, nome)**, por exemplo (open, fridge). Nem todas as combinações existem. O RU-LSTM
define um vocabulário de ações que aparecem nos dados ([FROM LITERATURE] ~3.800 para o EK-100).

**Cauda longa:** poucas ações (wash plate, take knife) concentram muitos exemplos, e milhares de
ações aparecem poucas vezes.

## 3. O protocolo de antecipação
Para cada segmento que começa no instante τ_s:

```
       janela de observação                τ_a
|=============================|......................|#### ação (τ_s → fim)
                        τ_s − τ_a                  τ_s
   o modelo só vê isto
```

- Observa-se o vídeo até **τ_s − τ_a**, com τ_a = 1 s no protocolo oficial.
- É preciso prever **verbo, nome e ação** do segmento que começa em τ_s.
- Métrica oficial: **mean top-5 recall por classe**, separada para verbo, nome e ação.

$$\text{MCR@5} = \frac{1}{|C|}\sum_{c \in C} \frac{\#\{i : y_i = c \ \wedge\ c \in \text{Top5}(\mathbf{p}_i)\}}{\#\{i : y_i = c\}}$$

Primeiro calcula-se o recall de cada classe e depois faz-se a média. Uma classe rara pesa o
mesmo que uma frequente, por isso o prior (que acerta nas frequentes) tem MCR baixo.

**Segmentos sobrepostos:** no EK-100, as ações podem sobrepor-se (lavar um prato enquanto se
abre a torneira). A "ação anterior" é a última que **começou** antes do instante de observação.

## 4. Divisões dos dados e fugas de informação (data leakage)
- `train` / `validation` são oficiais. O `test` não tem rótulos públicos (só o servidor do
  desafio os tem).
- Por isso, **a validação oficial é o nosso conjunto de teste**: só a usamos para relatar
  resultados, nunca para afinar.
- Para afinar hiperparâmetros (por exemplo, o α do Markov), separamos uma parte do train
  **por vídeo** (nunca por segmento). Se o mesmo vídeo estivesse dos dois lados, o modelo
  "via" a mesma cena no treino e no teste. Isso é *data leakage* e dá números inflacionados.
- Subconjuntos de análise: participantes nunca vistos (*unseen*) e ações raras (*tail*).

## 5. A matemática dos baselines

**Prior (frequência):** $\hat P(a) = \dfrac{N(a)}{N}$. Prevê o top-5 de $\hat P$ para toda a gente.

**Cadeia de Markov de ordem 1:** assume que o próximo passo só depende do anterior:
$$P(a_{n+1} \mid a_1,\dots,a_n) \approx P(a_{n+1} \mid a_n)$$
Estimativa por contagem (máxima verosimilhança), com **suavização de Laplace** para não dar
probabilidade zero a transições que nunca se viram:
$$\hat P(j \mid i) = \frac{C(i \to j) + \alpha}{C(i) + \alpha\,|A|}$$
- $C(i \to j)$ = quantas vezes j veio logo a seguir a i no treino
- $C(i)$ = quantas vezes i teve um sucessor
- $|A|$ = número de ações
- α > 0 controla a suavização. Com α grande, o Markov fica igual a uma distribuição uniforme.

**Backoff:** se a ação anterior nunca apareceu no treino, ou não existe (primeira ação do vídeo),
usa-se o prior.

**Exemplo numérico:** no treino, "open fridge" foi seguido 6 vezes por "take milk", 3 por
"take butter" e 1 por "close fridge" (C = 10). Com |A| = 4 e α = 1:
P(take milk | open fridge) = (6+1)/(10+4) = 0,50 · P(close fridge | open fridge) = (1+1)/14 ≈ 0,14.
Uma ação nunca vista a seguir recebe (0+1)/14 ≈ 0,07, em vez de 0.

**Verbo e nome a partir da ação:** a probabilidade de um verbo é a soma das probabilidades de
todas as ações com esse verbo, $P(v) = \sum_{a:\,verb(a)=v} P(a)$. O mesmo vale para os nomes.

## 6. O "quando" (preparação para a contribuição)
Como cada segmento tem o seu τ_s, o tempo entre o início de uma ação e o início da seguinte
calcula-se diretamente. Neste ciclo vamos só **medir a distribuição** desses tempos, sem os prever.

## 7. Alternativas e porque escolhi estas
- **n-gramas de ordem 2 ou mais:** mais contexto, mas com milhares de ações a maior parte dos
  pares nunca se vê (esparsidade). Fica para uma experiência depois.
- **Modelo de sequência neuronal só com rótulos (LSTM/transformer):** é bom, mas não é
  "o baseline mais simples". Vem a seguir.
- Escolhi o **Markov de ordem 1 com suavização** porque é transparente: cada número
  explica-se com contagens.
