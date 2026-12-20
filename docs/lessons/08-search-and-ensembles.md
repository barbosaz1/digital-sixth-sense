# Lição 08 — Afinar sem fazer batota: pesquisa de hiperparâmetros e ensembles

## 1. O objetivo
Pediste o modelo "o mais accurate possível". Há duas formas baratas de ganhar pontos sem mudar a
ideia do modelo:
1. **Pesquisa de hiperparâmetros:** experimentar várias combinações (tamanho, dropout, taxa de
   aprendizagem, …) e ficar com a melhor.
2. **Ensemble:** treinar vários modelos e juntar as previsões.

O perigo das duas é o mesmo: **escolher a olhar para o conjunto onde reportamos o resultado.**

## 2. A regra: escolher na afinação, reportar na validação
- Se testarmos 12 configurações e escolhermos a melhor **na validação**, o número da validação fica
  otimista: parte da "melhoria" é sorte (ruído) que escolhemos a dedo. Chama-se *overfitting ao
  conjunto de validação*.
- Por isso usamos os **vídeos de afinação** (10% dos vídeos de treino, separados desde o ciclo 3).
  Toda a escolha (configuração, época, τ, λ, que modelos entram no ensemble) é feita aí.
- A validação oficial só é vista no fim, uma vez. Os números da validação aparecem nas tabelas para
  leitura, mas não decidem nada.

## 3. Pesquisa aleatória (random search)
- Em vez de testar todas as combinações (grid search: 3×3×3×3×3×2×2×2 = 1944 treinos), escolhemos 12
  ao acaso.
- Porque funciona (Bergstra & Bengio, 2012): normalmente só 1 ou 2 hiperparâmetros importam muito.
  Com pesquisa aleatória, cada treino experimenta um valor novo **de cada** hiperparâmetro; numa
  grelha, repetimos muitas vezes os mesmos valores dos que importam.
- A configuração 0 é o modelo do ciclo 3, só com mais épocas: é a referência.

## 4. Porque um ensemble ajuda
- Dois modelos treinados com seeds diferentes erram em sítios **diferentes** (a inicialização e a
  ordem dos exemplos mudam o que cada um aprende).
- Juntar as previsões cancela parte desses erros. O ganho é maior quando os membros são bons e
  pouco correlacionados.
- **Como juntamos:** média das log-probabilidades (= média geométrica normalizada). Uma classe só fica
  no topo se a maioria dos membros a achar provável. A alternativa, a média das probabilidades, deixa
  um único membro muito confiante puxar o resultado.
- **Custo:** N vezes mais tempo de treino e de inferência. Para tempo real, isto conta.

## 5. Como ler os resultados
- Diferenças abaixo de ~0,5 pontos estão dentro da variação entre seeds (o desvio entre as seeds 0–2
  do ciclo 3 já era desse tamanho). Uma configuração só "ganha" se ganhar por mais do que isso.
- Uma melhoria na afinação que não aparece na validação é um sinal de que a pesquisa encontrou ruído.
  É o resultado mais comum, e é honesto reportá-lo.
