# Lição 04 — Reconhecer o presente, depois prever a transição

Fase 2/3 · Ciclo 4 · Passo A. Nasce do resultado do ciclo 1: com a ação anterior *verdadeira*,
um modelo de contagens iguala o RU-LSTM em nomes e ações.

## 1. A ideia
Em vez de pedir à rede que salte diretamente do vídeo para o futuro, partimos o problema em dois:
1. **Reconhecer o presente:** o que a pessoa está a fazer, ou acabou de começar, no instante t_obs.
   É reconhecimento de ações, um problema muito mais estudado e mais fácil do que a antecipação.
2. **Transição:** dado o presente, o que costuma vir a seguir. Essa "gramática" já a temos (Markov
   do ciclo 1), e é estimada com contagens em todo o treino.

## 2. A matemática
Pela **lei da probabilidade total**, somando sobre a ação anterior i (variável latente):
$$P(a_{\text{next}} \mid V) = \sum_i P(a_{\text{next}} \mid a_{\text{prev}}=i, V)\; P(a_{\text{prev}}=i \mid V)$$
Assumindo que, sabendo a ação anterior, o vídeo não acrescenta nada sobre a seguinte
(**independência condicional** $a_{\text{next}} \perp V \mid a_{\text{prev}}$):
$$P_{\text{fact}}(a_{\text{next}} \mid V) = \sum_i \underbrace{T_{i,\,\cdot}}_{\text{Markov}}\;\underbrace{P(a_{\text{prev}}=i\mid V)}_{\text{cabeça de contexto}} \quad\Longleftrightarrow\quad \mathbf{p}_{\text{fact}} = \mathbf{p}_{\text{ctx}}\, T$$
Em código é **uma multiplicação de matrizes**: `(N, A) @ (A, A) → (N, A)`.

A independência condicional é falsa na prática: o vídeo diz *como* a pessoa se move, e isso
importa para o verbo. Por isso **combinamos** com o modelo direto:
- **Mistura:** $\mathbf{p} = (1-\lambda)\,\mathbf{p}_{\text{direto}} + \lambda\,\mathbf{p}_{\text{fact}}$
- **Produto de especialistas (log-linear):**
  $\log \mathbf{p} \propto (1-\lambda)\log \mathbf{p}_{\text{direto}} + \lambda \log \mathbf{p}_{\text{fact}}$.
  Uma classe só fica com probabilidade alta se os **dois** concordarem.

λ afina-se no conjunto de afinação. Hipótese: λ > 0 melhora sobretudo os **nomes**.

## 3. Higiene experimental
- O Markov usado para afinar λ só pode ser contado nos **vídeos de treino que não são de
  afinação**. Se os vídeos de afinação entrassem nas contagens, o Markov já tinha "visto" as
  transições que estamos a avaliar.
- **Oráculo:** a mesma fórmula com a ação anterior verdadeira dá o teto (14,0 no ciclo 1). A
  distância entre o oráculo e o reconhecimento real mede **quanto se perde por reconhecer mal o presente**.
- Relatamos também a exatidão do reconhecimento do contexto (top-1 e top-5), para separar as duas
  fontes de erro.

## 4. Porque isto pode ser uma contribuição
A literatura de antecipação treina quase sempre modelos diretos (vídeo → futuro). Uma
decomposição explícita e interpretável (presente → futuro), com a matriz de transição visível,
deixa responder a perguntas como "o modelo errou porque não percebeu o que a pessoa estava a fazer,
ou porque o próximo passo era imprevisível?". Ainda não fiz uma pesquisa dirigida a isto. Antes de
dizer que é novo, procurar "two-stage anticipation recognition transition" / "next-action grammar"
(há trabalho antigo com gramáticas e HMMs de atividades).
