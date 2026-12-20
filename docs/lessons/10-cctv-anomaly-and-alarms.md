# Lição 10 — Câmaras de segurança: anomalias, furtos e alarmes com taxa de falsos alarmes controlada

## 1. O que vamos construir
Um modelo que vê o vídeo de uma câmara de segurança, segundo a segundo, e dá um **score de anomalia**.
Quando o score passa um limiar, dispara um **alarme**. Queremos três coisas:
1. que o alarme dispare em furtos, assaltos e outras situações anormais;
2. que dispare **cedo** (de preferência antes de a situação estar no auge);
3. que os falsos alarmes fiquem **dentro de um orçamento** que o dono da loja escolhe, e que esse
   orçamento possa mudar com a hora (aberto vs fechado).

## 2. Os dados: UCF-Crime
- 1900 vídeos reais de câmaras de vigilância (YouTube e notícias), 128 horas.
- 13 classes de anomalia: abuso, detenção, fogo posto, agressão, **assalto a casa/loja (Burglary)**,
  explosão, luta, acidente, **roubo com ameaça (Robbery)**, tiroteio, **furto em loja (Shoplifting)**,
  **furto (Stealing)** e vandalismo. As quatro a negrito são a "família furto" desta issue.
- **Treino: só sabemos a etiqueta do vídeo inteiro** ("este vídeo tem um furto algures"), não o
  momento. Isto chama-se **supervisão fraca**.
- **Teste:** 290 vídeos com o início e o fim de cada anomalia anotados frame a frame.
- Usamos as **features CLIP** (ViT-B/16) que os autores do VadCLIP publicaram: um vetor de 512 números
  por cada 16 frames (0,53 s). Não precisamos dos vídeos para treinar.

## 3. Multiple-instance learning (MIL)
Ideia: um vídeo é um "saco" de pedaços (snippets).
- Saco **anormal**: pelo menos um pedaço é anormal.
- Saco **normal**: todos os pedaços são normais.

O modelo dá um score a cada pedaço. O score do vídeo é a **média dos k maiores** (k = comprimento/16).
Treinamos esse score do vídeo com a etiqueta do vídeo. Efeito:
- nos vídeos normais, o modelo aprende a baixar até os pedaços mais "estranhos";
- nos anormais, aprende a subir alguns pedaços, e o resto fica livre.

Dois termos extra: **suavidade** (o score não deve saltar de pedaço para pedaço) e **esparsidade**
(num vídeo anormal, a maior parte do tempo ainda é normal).

A cabeça de **classe** (qual das 13 anomalias) é treinada nos mesmos k pedaços dos vídeos anormais.

## 4. Porquê um modelo causal
O VadCLIP e quase todos os métodos com melhores números olham para o vídeo inteiro (passado e
futuro) antes de dar o score de um momento. Numa câmara ao vivo, o futuro não existe.
O nosso modelo é uma **TCN causal**: convoluções 1-D com padding só à esquerda e dilatações
1, 2, 4, 8, 16. Cada score vê os últimos 63 pedaços (~34 s) e nada à frente. Há um teste
(`test_model_is_causal`) que muda o futuro e verifica que o passado não muda.

Preço: os números de AUC ficam abaixo dos métodos offline. Comparar com eles diretamente seria
injusto (para eles, não para nós).

## 5. A métrica padrão e as nossas
- **AUC ao nível do frame** (padrão do UCF-Crime): junta todos os frames de teste e mede se os anormais
  têm score maior do que os normais. É dominada pelos vídeos normais, que são fáceis.
- **AUC só nos vídeos anormais:** mais exigente, mede se o modelo sabe **quando** dentro do vídeo.
- **AUC por classe** (vídeos dessa classe + vídeos normais) e para a família furto.
- **Antes do início (pre-onset):** os 10 s antes do início anotado contra os frames normais. Parece
  medir aviso antecipado, mas engana: se o modelo reconhece "um vídeo do tipo crime" (a câmara, o local,
  a qualidade da imagem), os vídeos anormais têm score alto desde o primeiro segundo. Chama-se
  **viés de cena**. A forma correta é comparar cada vídeo **consigo próprio**: os 10 s antes do início
  contra o princípio do mesmo vídeo. Foi o que fizemos no ciclo 10, e mudou a conclusão.

## 6. Alarme com taxa de falsos alarmes garantida (conformal)
O score sozinho não chega: é preciso um limiar. Escolher "0,5" não diz nada sobre quantos falsos
alarmes vamos ter.

Receita (a mesma ideia da lição 5):
1. Guardamos 15% dos vídeos **normais** de treino só para calibrar (o modelo nunca os viu).
2. Cortamo-los em janelas de 1 minuto e guardamos o score **máximo** de cada janela.
3. O limiar é o quantil conformal desses máximos ao nível 1 − α.

Garantia: num minuto normal novo, a probabilidade de alarme é ≤ α. Por exemplo, α = 0,02 dá no máximo
2% dos minutos normais com alarme. Cuidado: os minutos do mesmo vídeo estão correlacionados, por isso
a garantia é aproximada. Verificamos nos vídeos normais de teste.

## 7. A hora do dia (decisão tua: contexto configurável)
Não aprendemos nada a partir da hora (o UCF-Crime nem tem a hora dos vídeos). Em vez disso, a loja
escreve um ficheiro (`configs/store_hours.json`) com períodos e o **orçamento de falsos alarmes**
de cada um:

| Período | Horas | α (minutos normais com alarme) | Porquê |
|---|---|---|---|
| aberto | 9–20 | 0,02 | muita gente, funcionários presentes: poucos alarmes |
| a fechar | 20–22 | 0,05 | menos gente, mais risco |
| fechado | 22–9 | 0,20 | qualquer atividade importa: mais sensível |

A mesma calibração transforma cada α num limiar. Vantagens: é transparente (o dono vê e muda os
números), não inventa dados e a garantia mantém-se em cada período.

## 8. Limites, ética e RGPD
- **O modelo não identifica pessoas** e não deve ser usado para isso. Dá um score a uma cena.
- **Viés dos dados:** vídeos do YouTube, muitos de notícias, e muitos de fora da Europa. Os "normais"
  não são uma loja portuguesa. Antes de usar a sério, é preciso calibrar com vídeo normal **da própria
  câmara** (o passo 6 já está pronto para isso).
- **Humano no circuito:** o alarme serve para chamar a atenção de uma pessoa, nunca para decidir
  sozinho (acusar, bloquear portas, chamar a polícia).
- **RGPD:** videovigilância exige finalidade definida, aviso visível, prazo de conservação curto e,
  em muitos casos, uma avaliação de impacto (AIPD). Processar só features e scores, sem guardar
  imagens, reduz o risco. O AI Act classifica alguns usos de vigilância (por exemplo identificação
  biométrica à distância) como proibidos ou de alto risco: este projeto fica longe disso de propósito.
- **Falsos positivos têm custo humano:** uma pessoa inocente abordada por causa de um alarme. Por isso
  o orçamento α é a peça central, não um pormenor.
