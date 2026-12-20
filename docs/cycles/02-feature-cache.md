# Ciclo 2 — Cache compacta das features de vídeo (passos B, C, D)

Lição (passo A): `docs/lessons/02-video-features.md`. Código escrito pela IA.

## C. Como o código funciona
Ficheiros: `src/dss/data/features.py`, `scripts/extract_features.py`, `scripts/download_features.sh`.

1. **Download** (`scripts/download_features.sh`): `curl -C -` retoma de onde parou se a ligação
   cair, com até 5 tentativas por ficheiro. Ordem: obj (45 GB), rgb (89 GB), flow (89 GB).
2. **Frames a ler** (`anchored_frames`): para o início `s` (30 fps), calcula
   `floor((s/30 − 0.25·k)·30)` para k = 14…1 → matriz `(N, 14)`. O `+1e-9` protege contra erros
   de vírgula flutuante (por exemplo 7,5 frames = 0,25 s). O mínimo é o frame 1.
3. **Leitura única e ordenada** (`extract_anchored`):
   - junta todos os pares (vídeo, frame) → `941.038` pedidos no treino
   - remove os repetidos (janelas de ações próximas partilham frames) → **876.943** frames únicos
   - ordena por vídeo e frame. As chaves LMDB estão ordenadas da mesma forma, por isso a leitura
     é quase sequencial no disco.
   - lê cada frame uma vez para uma tabela `(876943, 352)` em float16. Se uma chave faltar, recua
     no máximo 1 s, **nunca avança**.
4. **Reconstrução:** `pos = index.get_indexer(pares)` dá, para cada (amostra, passo), a linha da
   tabela. Depois copia-se em blocos de 4096 amostras para um `memmap` `(N, 14, D)`.
5. **Proteção contra misturas:** o `.json` guarda um hash SHA-1 da lista de `narration_id`. O
   `load_anchored(path, segments)` recusa carregar uma cache feita para outra ordem ou outro
   conjunto de segmentos.

**Formas:** obj treino `(67217, 14, 352)` · obj validação `(9668, 14, 352)`. Depois: rgb e flow
`(·, 14, 1024)`.

## D. Execução e verificação [VERIFIED]
| | obj treino | obj validação |
|---|---|---|
| Frames únicos lidos | 876.943 | 128.315 |
| Frames em falta / substituídos | 0 / 0 | 0 / 0 |
| Tempo | 73,5 s | 10,8 s |

- **Entradas no LMDB obj:** 10.804.470 (frames a 30 fps), valores de 1408 bytes = 352 × float32.
- **Verificação independente:** 600 valores aleatórios da cache comparados com o LMDB original →
  erro relativo máximo de **0,00049**, que é o arredondamento esperado de float16.
- **Testes:** `tests/test_features.py` confirma que nenhum frame é posterior ao seu instante, a
  ordem dos frames, o limite no início do vídeo e os 11 passos utilizáveis com τ_a = 1 s.

## Limitações
- Ações no início do vídeo (com menos de 3,5 s de passado) repetem o frame 1 nos primeiros
  passos. O RU-LSTM descarta esses exemplos; nós mantemo-los para avaliar todos os 9.668.
- A cache só serve o protocolo "ancorado no início da ação". O "quando" vai precisar de uma grelha
  regular sobre o vídeo inteiro (ciclo futuro).
