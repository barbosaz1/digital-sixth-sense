# Lição 03 — O primeiro modelo com visão: um transformer temporal causal

Fase 1/2 · Ciclo 3 · Passo A.

## 1. O que vamos construir
Um modelo que recebe a sequência de features antes de uma ação (14 passos de 0,25 s, com RGB,
flow e obj) e prevê a ação seguinte. Com um truque, **prevê ao mesmo tempo para todos os τ_a**
(de 3,25 s a 0,25 s). Assim, num só treino, obtemos a curva da RQ2: como piora a previsão
quando se tenta ver mais longe.

## 2. Do scikit-learn às redes neuronais (o mínimo necessário)
- Uma **camada linear** é `y = W x + b`, como na regressão logística. Com `x` de 1024 números e
  `y` de 256, `W` tem 256 × 1024 pesos.
- **Não-linearidade** (GELU/ReLU): sem ela, empilhar camadas lineares seria só uma grande camada
  linear.
- **Softmax** transforma pontuações (*logits*) em probabilidades: $p_c = e^{z_c} / \sum_j e^{z_j}$.
- **Cross-entropy** (a mesma *log-loss* do scikit-learn): $\mathcal{L} = -\log p_{y}$. Penaliza
  dar pouca probabilidade à classe certa. É a NLL do ciclo 1.
- **Treino** = descida do gradiente: calcula-se $\partial \mathcal{L} / \partial W$ por
  *backpropagation* e anda-se um pouco no sentido contrário. **AdamW** é uma versão que adapta o
  passo a cada peso e aplica *weight decay* (regularização L2 desacoplada).
- **Dropout:** durante o treino, desliga aleatoriamente uma fração dos neurónios. Isto obriga a
  rede a não depender de um só sinal e reduz o overfitting.

## 3. Atenção (o coração do transformer)
Cada passo temporal $t$ tem um vetor $h_t$ (d = 256). Calculam-se três projeções:
$q_t = W_Q h_t$ (o que procuro), $k_t = W_K h_t$ (o que ofereço) e $v_t = W_V h_t$ (o que entrego).
$$\text{Atenção}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$
- $QK^\top$ é uma matriz (T × T) de semelhanças: quanto o passo $t$ deve "olhar" para o passo $s$.
- A divisão por $\sqrt{d_k}$ evita que o softmax sature quando $d_k$ é grande.
- **Máscara causal** $M$: põe $-\infty$ onde $s > t$. Depois do softmax, isso dá peso 0, e o passo
  $t$ só vê o passado.
- **Multi-head:** 4 atenções em paralelo, cada uma com d/4 dimensões, para captar relações diferentes.

**Formas dos tensores:** entrada `(B, T, d)` → Q, K, V `(B, heads, T, d/heads)` → pesos
`(B, heads, T, T)` → saída `(B, T, d)`.

## 4. O truque multi-horizonte
Com a máscara causal, a saída no passo $j$ só depende dos passos $0..j$. O passo $j$ está
$(14 - j) \times 0{,}25$ s antes da ação. Por isso **a saída do passo $j$ é uma previsão com
τ_a = (14 − j) × 0,25 s**, e treinamos a perda em todos os passos. A avaliação oficial (τ_a = 1 s)
lê a saída do passo $j = 10$ (o 11.º passo). Esta ideia segue a da cabeça antecipativa do AVT
(Girdhar & Grauman, 2021).

## 5. Fusão das modalidades
Cada modalidade tem a sua projeção linear para d = 256 e uma LayerNorm. Depois somam-se as três.
Alternativas:
- **concatenar:** mais parâmetros, e resultado parecido
- **fusão tardia** (um modelo por modalidade, com as probabilidades combinadas): é o que o RU-LSTM faz
- **atenção entre modalidades:** mais complexo, e fica para depois, se valer a pena
Escolhi a soma porque é simples e robusta. Além disso, permite *modality dropout* (desligar uma
modalidade inteira durante o treino), para o modelo não depender só de uma.

## 6. Cauda longa: *logit adjustment*
O MCR@5 dá o mesmo peso a classes raras e frequentes, mas a cross-entropy aprende a favorecer as
frequentes. A correção de Menon et al. (ICLR 2021, *Long-tail learning via logit adjustment*)
*(memória; confirmar o PDF)* é subtrair, na inferência, $\tau \log \pi_c$ aos logits, onde
$\pi_c$ é a frequência da classe no treino:
$$z'_c = z_c - \tau \log \pi_c$$
Isto dá um "empurrão" às classes raras. τ afina-se no conjunto de afinação e **nunca** na
validação oficial. É uma ablação clara: com e sem ajuste.

## 7. Perda multi-tarefa
$$\mathcal{L} = \text{CE}_{\text{ação}} + 0{,}5\,(\text{CE}_{\text{verbo}} + \text{CE}_{\text{nome}})$$
Os verbos e os nomes têm muito mais exemplos por classe do que as ações (97 e 300 contra 3806).
As cabeças auxiliares ajudam a camada partilhada a aprender estrutura útil.

## 8. Escolhas e alternativas
- **LSTM** (como o RU-LSTM): processa um passo de cada vez. O transformer vê todos os passos em
  paralelo e treina mais depressa na GPU.
- **Modelo maior:** com ~67 mil exemplos, um modelo grande faz overfitting. Por isso fica pequeno
  (2 camadas, d = 256) e regularizado.
- Tudo o que se afina (época de paragem, τ do logit adjustment) usa os 10% de vídeos de treino
  separados, como no ciclo 1.
