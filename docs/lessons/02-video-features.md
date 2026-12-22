# Lição 02 — Features de vídeo: o que são, de onde vêm e como as guardamos

Fase 1 · Ciclo 2 · Passo A.

## 1. O que vamos construir
Um extrator que lê as features do RU-LSTM (223 GB em LMDB, uma por frame a 30 fps) e guarda só
o que os nossos modelos precisam: **14 instantes antes de cada ação, de 0,25 em 0,25 s**
(3,5 s → 0,25 s antes do início). O resultado é um array compacto `(N, 14, D)` em float16
(~5 GB no total), que se lê em segundos. O treino passa a ser rápido, e o LMDB gigante pode ir
para o arquivo.

## 2. O que é uma "feature"
Uma imagem de 1920×1080 tem ~6 milhões de números. Uma **feature** é um vetor curto (por exemplo
1024 números) produzido por uma rede já treinada, que resume o que interessa na imagem: objetos,
mãos, movimento. Imagens parecidas dão vetores próximos. É uma **representação aprendida**.

O RU-LSTM disponibiliza três "modalidades":
| Modalidade | Rede que a produziu | D | O que capta |
|---|---|---|---|
| **RGB** | TSN com BNInception, treinada no EPIC | 1024 | aparência: que objetos e que cena |
| **Flow** | o mesmo, mas sobre **fluxo ótico** | 1024 | movimento: para onde se mexem os píxeis |
| **Obj** | detetor Faster R-CNN (352 classes de objetos) | 352 | que objetos estão presentes (pontuações por classe) |

**Fluxo ótico:** para cada píxel, um vetor (dx, dy) que diz para onde ele se moveu entre dois
frames. Uma mão a aproximar-se do frigorífico aparece como um campo de setas na direção dele.
Ajuda nos **verbos** (o movimento), que foi onde o Markov falhou no ciclo 1.

## 3. Porque não treinamos a rede de imagem
Treinar uma CNN sobre 20 milhões de frames precisa de semanas de GPU. Com features congeladas, o
custo pesado já foi pago, e nós treinamos só a parte **temporal**: como os vetores evoluem e o que
vem a seguir. É a estratégia de computação definida no início do projeto. A limitação é que não podemos
melhorar o que a rede de imagem "vê".

## 4. Amostragem temporal
Para uma ação que começa no frame `s` (30 fps), os instantes amostrados são:
$$t_k = \frac{s}{30} - 0.25\,k,\quad k = 14, 13, \dots, 1 \qquad \text{frame}_k = \lfloor 30\, t_k \rfloor$$
O `floor` garante que nunca se usa um frame **depois** do instante pedido. É essencial na
antecipação: um único frame do futuro já seria fuga de informação.

Para τ_a = 1 s usamos só os passos com t_k ≤ s/30 − 1, ou seja k = 14…4, que são 11 passos
(2,75 s de observação). É exatamente o ponto de 1 s do RU-LSTM. Ter os 14 passos guardados permite
testar outros τ_a (RQ2) sem extrair nada de novo.

**Forma dos dados:** RGB `(N, 14, 1024)` · Flow `(N, 14, 1024)` · Obj `(N, 14, 352)`.

## 5. LMDB e porquê compactar
O **LMDB** é uma base de dados chave → valor guardada num único ficheiro mapeado em memória. A
chave é `"P01_01_frame_0000000123.jpg"` e o valor são os bytes de 1024 float32. É ótimo para
acesso aleatório, mas o ficheiro tem 89 GB: não cabe na RAM (16 GB), e ler milhões de chaves
dispersas em cada época seria lento.

Compactar significa ler cada frame preciso **uma vez** (em ordem, para o disco ler sequencialmente)
e escrever um array contíguo. **float16** ocupa metade do espaço. A perda de precisão (~3 dígitos)
é irrelevante para features que depois passam por uma rede.

## 6. Alternativas
- Ler diretamente do LMDB em cada época: simples, mas lento e preso aos 89 GB.
- Guardar os 30 fps completos: não precisamos de tanto. A 4 fps já está o que o protocolo usa.
- **Grelha regular de 4 fps para o vídeo inteiro:** útil para o "quando" (instantes de observação
  quaisquer). Fica para o ciclo do "quando".
