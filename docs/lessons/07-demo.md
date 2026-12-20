# Lição 07 — A demo: ver o "sexto sentido" a funcionar num vídeo

## 1. O que vamos construir
Uma página que toca um vídeo de validação (P08_14, 2 min 32 s, participante P08) e mostra, a cada
0,25 s, o que o sistema pensa **naquele instante, só com o passado**:
- as 5 próximas ações mais prováveis
- os conjuntos conformal de verbo e de nome (90%)
- a probabilidade de começar uma ação no próximo segundo, e o intervalo de tempo até ela
- o α do ACI, que muda quando o sistema confirma ou falha as suas previsões

O vídeo nunca foi visto no treino, nem na afinação.

## 2. Que modelo corre na demo, e porquê
Há dois modelos no projeto:
- **O modelo de antecipação** (ciclos 3–4) só foi treinado em janelas que acabam exatamente 1 s
  antes do início de uma ação. Usá-lo noutro instante seria pô-lo fora da distribuição de
  treino.
- **O modelo "o quê + quando"** (ciclo 6) foi treinado em **qualquer instante** do vídeo. É este
  que corre a cada 0,25 s.

O modelo de antecipação aparece como **marcas** na linha do tempo. Em cada ação real, 1 s antes
do início, a marca diz se o top-5 oficial (o protocolo do benchmark) acertou ou falhou.

Consequência honesta: a previsão "a qualquer instante" é mais fraca (MCR@5 9,4) do que a do
protocolo (17,0). Prever a próxima ação a 6 s de distância é mais difícil do que a 1 s.

## 3. O ciclo de validação com atraso (o "passo 5", agora realista)
No ciclo 5, o ACI recebia a resposta certa logo a seguir a cada previsão. Num sistema real, a
previsão feita no instante t só se confirma **quando a próxima ação começa** (em t + Δ). Por isso
a demo guarda cada previsão numa fila e só atualiza o α quando chega a hora da verdade:

    α_{t+1} = α_t + γ (α − err), aplicado quando a ação prevista começa (ou ao fim de 8 s)

As previsões feitas com mais de 8 s de antecedência (censuradas) não têm ação para confirmar e
não atualizam nada. É mais lento a reagir do que a versão do ciclo 5, mas não faz batota.

## 4. Como ler a página
- **Barra de iminência**, em cima da linha do tempo: a altura é P(começa uma ação em ≤ 1 s). Os
  inícios reais estão marcados por baixo. Um bom modelo tem picos pouco antes de cada início.
- **Intervalo "quando"**: [mínimo, máximo] com 80% de confiança. Se o máximo for "≥ 8 s", o
  modelo admite que pode não acontecer nada tão cedo.
- **Conjuntos**: poucos elementos quer dizer confiança; muitos quer dizer dúvida. O tamanho é a
  incerteza tornada visível.
- **Cores das marcas**: verde quando a ação real estava no top-5 oficial, vermelho quando não
  estava.

## 5. Alternativas
- Correr um modelo de vídeo de ponta a ponta sobre os pixels: precisa de muito mais GPU e de
  descarregar os frames. Aqui reutilizamos as features congeladas do RU-LSTM, que já estão na
  grelha de 4 fps.
- Desenhar por cima do vídeo (HUD): mais cinematográfico, mas esconde a imagem. Escolheste o
  painel lateral.
