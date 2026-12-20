# Ciclo 3 — Transformer temporal causal (passos B, C, D)

Lição: `docs/lessons/03-temporal-transformer.md`. Código escrito pela IA. Os números estão em
`docs/RESULTS.md`, gerados a partir de `results/cycle3_*.json`.

## C. Como o código funciona

### Ficheiros
- `src/dss/models/anticipation.py`: `ModalityProjection` e `AnticipationTransformer`
- `scripts/train_anticipation.py`: treino, escolha da época, logit adjustment, avaliação
- `tests/test_model.py`: formas, **causalidade** e modality dropout

### Formas dos tensores (rgb + flow + obj, batch B = 256)
| Passo | Tensor | Forma |
|---|---|---|
| entrada | rgb / flow / obj (float16, na GPU) | (B, 14, 1024) / (B, 14, 1024) / (B, 14, 352) |
| `ModalityProjection` (Dropout 0,5 → Linear → LayerNorm) | cada modalidade | (B, 14, 256) |
| `fuse`: empilhar | h | (3, B, 14, 256) |
| modality dropout (só no treino) | máscara `keep` | (3, B) → soma reescalada → (B, 14, 256) |
| + embedding posicional aprendido | `self.pos` | (1, 14, 256) |
| 2 × `TransformerEncoderLayer` (pré-norma, 4 cabeças, FFN 1024, GELU) | atenção por cabeça | (B, 4, 14, 14) |
| máscara causal | `triu(−inf, diagonal=1)` | (14, 14) |
| cabeças | action / verb / noun / context | (B, 14, 3806) / (B, 14, 97) / (B, 14, 300) / (B, 14, 3806) |

O passo `j` corresponde a τ_a = (14 − j) × 0,25 s. O protocolo oficial (τ_a = 1 s) lê `j = 10`
(`OFFICIAL_STEP`).

### Fluxo do treino
1. `load_split` copia as caches para a GPU **em blocos de 8192**, para a RAM nunca ter duas cópias
   (o PC tem 16 GB e o ambiente gráfico já usa uma boa parte).
2. A cada época, uma permutação aleatória dos índices de treino (que excluem os vídeos de
   afinação); o batch é indexado diretamente na GPU, sem DataLoader.
3. Perda = CE(ação) + 0,5·CE(verbo) + 0,5·CE(nome), **em todos os 14 passos** (multi-horizonte),
   com label smoothing de 0,1. A isto soma-se 0,5·CE(contexto) só no passo oficial (ciclo 4).
4. `autocast(bfloat16)`: a matemática pesada corre em 16 bits (os Tensor Cores da RTX 3060);
   a perda calcula-se em float32.
5. `clip_grad_norm_(1.0)` evita passos gigantes. O `OneCycleLR` aquece o learning rate nos
   primeiros 10% e depois baixa-o em cosseno.
6. No fim de cada época: MCR@5 de ações no passo oficial, no conjunto de afinação. Guarda-se o
   melhor estado (*early stopping* por seleção).
7. Depois do treino: escolhe-se τ do logit adjustment em {0 … 1,5} no conjunto de afinação; só
   então se avalia na validação oficial, **uma vez**.

### Decisões
- **As features ficam todas na GPU:** com 5,2 GB em float16 cabem nos 12 GB e o treino fica
  limitado pela GPU, não pelo disco (o SSD está a USB 2.0).
- **A seleção da época e do τ usa os vídeos de afinação:** a validação oficial fica intacta.
- **Avaliação na CPU em float16:** as previsões de todos os passos (9.668 × 14 × 3.806) ocupariam
  2 GB de GPU. Na CPU em float16 ocupam 1 GB de RAM.

### Casos em que pode falhar
- O desempenho depende das features congeladas do RU-LSTM. Se elas não "virem" algo (por exemplo,
  a direção do olhar), o modelo também não vê.
- Classes que nunca aparecem no treino (3,8% da validação) só entram no top-5 por acaso.
- O logit adjustment melhora o MCR (média por classe) mas **piora** o top-5 global. É uma troca,
  não um ganho grátis (ver RESULTS.md: top-5 de ações cai quando o MCR sobe).

## D. Verificação
- `tests/test_model.py::test_causality_future_steps_do_not_change_past_outputs`: alterar os passos
  4–5 não muda as saídas dos passos 0–3. Isto prova que a máscara causal funciona e que as
  previsões a τ_a maiores nunca veem o futuro.
- Smoke test com features aleatórias deu MCR ≈ 0,4% (o nível do prior), como devia.
- Resultados reais e várias seeds: `docs/RESULTS.md`.

## E. Leitura dos resultados com todas as modalidades (2026-12-20)
Números exatos: `docs/RESULTS.md`. Os valores são a média ± desvio de 3 seeds.

1. **Supera o RU-LSTM com as mesmas features.** O transformer causal com rgb + flow + objetos,
   fundido com o reconhecer-depois-transitar, dá ação 17,0 ± 0,0. O RU-LSTM dá 14,0, com as
   mesmas features congeladas e na mesma validação. Em verbos: 39,1 contra 27,8. Em nomes: 37,8
   contra 30,8. **Não é o estado da arte:** os métodos com backbones de vídeo modernos e treino
   de ponta a ponta estão acima. É uma comparação justa porque o ponto de partida é igual.
2. **Ablação por modalidade:**
   - só objetos: 10,6
   - rgb + objetos: 16,5
   - rgb + flow + objetos: 16,5 ± 0,2

   - só flow: 8,2
   - só RGB: 14,3 (sozinho já iguala o RU-LSTM com as três modalidades)

   O RGB é a modalidade mais forte. Os objetos juntam-lhe +2,2. O flow, sozinho, é o mais fraco e
   não acrescenta nada aos outros dois.
3. **Verbo pela soma das ações > cabeça de verbo** (37,9 contra 31,7). Somar as probabilidades
   das ações aproveita a estrutura verbo–nome, que a cabeça de verbo isolada não vê.
4. **A fusão com a cadeia de transições ajuda o modelo completo:** +0,5 em ações nas 3 seeds, com
   desvio quase nulo. **Não ajuda sempre:** com só RGB dá +0,1 e com só flow dá −0,3. A afinação
   escolhe λ nos vídeos de afinação, e o ganho na afinação nem sempre passa para a validação. O reconhecimento do contexto subiu de 36% (objetos) para 48% (top-5). Ainda
   assim é o ponto fraco: com o contexto verdadeiro, o mesmo `T` dá ~14.
5. **Curva de horizonte:** de 18,1 a 0,25 s até 10,2 a 3,5 s. A queda é suave: o modelo ainda vê
   alguma coisa a 3,5 s.
6. **Treino:** a melhor época foi muitas vezes a última. Treinar mais tempo (60–80 épocas) é um
   ganho provável e barato (~4 min por corrida).
