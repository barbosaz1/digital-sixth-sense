# Lição 05 — Conformal prediction: "o quê", com uma garantia

Fase 4 · Ciclo 5 · Passo A. Esta é a primeira peça da contribuição proposta (lacunas G1 e G5).

## 1. O problema
O modelo dá probabilidades, mas "70%" nem sempre quer dizer 70%: as redes neuronais costumam ser
**sobreconfiantes**. Para um sistema que avisa uma pessoa, precisamos de uma promessa verificável:
*"a ação certa está neste conjunto 90% das vezes"*.

## 2. A receita (split conformal)
1. Separar um **conjunto de calibração** com n exemplos que o modelo nunca usou para treinar.
2. Definir uma **pontuação de não-conformidade** s(x, y): grande quando y "não combina" com x.
3. Calcular s em todos os exemplos de calibração e tirar o quantil
   $$\hat q = \text{Quantil}\Big(s_1,\dots,s_n;\ \tfrac{\lceil (n+1)(1-\alpha)\rceil}{n}\Big)$$
4. Para um exemplo novo: $C(x) = \{\,y : s(x,y) \le \hat q\,\}$.

**Garantia:** se a calibração e o teste forem **permutáveis** (*exchangeable*, por exemplo i.i.d.),
$$P\big(y_{\text{novo}} \in C(x_{\text{novo}})\big) \ge 1-\alpha$$
**qualquer que seja o modelo**. Um modelo mau não quebra a garantia, só dá conjuntos maiores.
O "+1" no quantil conta o próprio exemplo de teste: entre n+1 pontuações permutáveis, a do teste
tem a mesma probabilidade de ficar em qualquer posição.

Exemplo: n = 9, α = 0,2 → ⌈10 × 0,8⌉ / 9 = 8/9 → q̂ é a 8.ª menor das 9 pontuações.

## 3. Duas pontuações
- **LAC / THR** (Sadinle et al., 2019) *(memória)*: $s = 1 - p_y$. Dá os conjuntos mais pequenos
  em média, mas tende a falhar mais nos exemplos difíceis.
- **APS** (Romano et al., 2020) *(memória)*: ordena as classes por probabilidade e soma até chegar à
  verdadeira; s = massa acumulada (com um sorteio para desfazer empates). Os conjuntos **adaptam-se**:
  pequenos quando o modelo está seguro, grandes quando não está. Isto aproxima a cobertura
  *condicional*, ou seja, a cobertura em cada tipo de exemplo, que é o que importa na prática.

## 4. O que se mede
- **Cobertura marginal** (deve dar ≥ 1 − α) e **tamanho médio do conjunto** (quanto menor, melhor).
- **Cobertura por subconjunto** (participantes nunca vistos, classes raras). A garantia é só
  *marginal*: pode falhar em grupos específicos, e é importante mostrar onde falha.
- Repetimos 20 divisões aleatórias **por vídeo** da validação oficial em calibração e teste, e
  relatamos a média ± o desvio-padrão. A validação nunca foi usada para escolher nada, por isso é
  uma calibração limpa.

## 5. Quando a permutabilidade falha: o ciclo de validação (o teu passo 5)
Se calibrarmos com dados do treino e aplicarmos a participantes novos, a distribuição muda e a
cobertura pode cair. A **Adaptive Conformal Inference** (Gibbs & Candès, 2021) *(memória)*
corrige isto *online*, à medida que os eventos acontecem:
$$\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \text{err}_t), \qquad \text{err}_t = \mathbb{1}[y_t \notin C_t]$$
Quando falha (err = 1), α_t desce, o quantil sobe e os conjuntos crescem. Quando acerta, os
conjuntos encolhem devagar. Garantia: a **taxa de erro de longo prazo** converge para α, mesmo
com mudanças de distribuição arbitrárias. É exatamente o passo "Validação: comparar a previsão
com a realidade e corrigir-se".

## 6. Uma limitação honesta (já sabemos que vai acontecer)
Com 3806 ações e um top-5 de ~30%, ter 90% de cobertura em **ações** vai precisar de conjuntos
com dezenas ou centenas de elementos. Isso não é um erro: é o modelo a dizer honestamente quão
incerto é o futuro. Para **verbos** (97) e **nomes** (300) os conjuntos serão bem mais úteis.
Também vamos medir α = 0,2 (80%), que é mais realista para um aviso prático.
