# Lição 14 — Ser bom em casa não é ser bom fora de casa

## 1. Dois testes, duas perguntas
- **UCF-Crime** (câmaras parecidas com as do treino): o modelo aprendeu bem este tipo de vídeo?
- **XD-Violence** (filmes, notícias, internet; nada disto no treino): o modelo percebe o que é violência, ou só
  decorou as câmaras?

A memória da câmara melhorou o primeiro e piorou o segundo. Se só víssemos o primeiro, tínhamos escolhido mal.

## 2. Partir do que já se sabe
O CLIP aprendeu com centenas de milhões de imagens com texto. Se perguntarmos "isto parece mais *um assalto* ou *uma
rua normal*?", ele já responde razoavelmente, sem treino. A isto chama-se **zero-shot**.

Um treino pequeno pode *apagar* esse conhecimento. Por isso a nossa rede calcula:

    score = resposta do CLIP + correção aprendida

A correção começa em zero. Antes do treino, a rede é exatamente o CLIP; depois, só se afasta dele quando os dados
o justificam.

## 3. Treinar menos
Quanto mais épocas, mais a rede se adapta ao UCF-Crime, incluindo a manias só dele. Com 8 épocas em vez de 30, o AUC
no XD subiu de 0,820 para 0,842 e o dos furtos no UCF desceu de 0,819 para 0,752. É uma troca, não um ganho grátis.
Juntar redes dos dois tipos ficou com quase o melhor de cada.

## 4. Sementes: a sorte engana
Com 3 sementes o modelo parecia dar 0,831 no XD. Com 5, deu 0,820. Um resultado de poucas sementes é uma amostra
pequena.

## 5. Um teste gasta-se
Cada vez que olhamos para um teste e mudamos algo por causa dele, ele passa a fazer parte do treino, em ponto
pequeno. Por isso:
- escrevemos a escolha final **antes** de abrir os 200 vídeos finais
- abrimo-los uma vez
- publicámos o que saiu: um empate com o modelo antigo

O XD já foi visto muitas vezes. O número dele é uma boa pista, não uma prova.
