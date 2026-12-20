# Ciclos 4 e 5 — Reconhecer-depois-transitar e conformal "o quê" (passos B, C, D)

Lições: `docs/lessons/04-recognise-then-transition.md` e `docs/lessons/05-conformal-prediction.md`.
Código escrito pela IA. Números: `docs/RESULTS.md`.

## Ciclo 4 — C. Como o código funciona (`scripts/fuse_context.py`)
1. **Cabeça de contexto** (`AnticipationTransformer.head_context`): treinada no passo oficial para
   prever `prev_action`, a última ação iniciada até t_obs. Os exemplos sem ação anterior
   (`prev = −1`) são ignorados com `ignore_index=-1`.
2. **Matriz de transição** `T` (3806 × 3806, float32, 58 MB, na GPU): é o `MarkovBaseline` do
   ciclo 1, mas **contado só nos vídeos de treino fora da afinação**. As linhas sem dados recebem o
   prior (backoff).
3. `p_fact = p_ctx @ T`: (N, 3806) @ (3806, 3806). Na validação são ~140 GFLOP, menos de 1 s na GPU.
4. **Duas fusões:** mistura `log((1−λ)·p_dir + λ·p_fact)` e produto de especialistas
   `(1−λ)·log p_dir + λ·log p_fact`. Grelha: 2 tipos × 9 λ × 6 τ de logit adjustment, avaliada no
   conjunto de afinação.
5. **Verbos e nomes da fusão:** `index_add_` soma as probabilidades das ações por verbo e por nome.
6. **Saídas:** relatório (direto, só fatorizado, oráculo, melhor fusão), exatidão do reconhecimento
   do contexto, e o ficheiro `preds/{tag}_seed0_fused.npz` para o ciclo 5.

**Porque o oráculo usa o mesmo `T`:** assim a diferença "oráculo − fatorizado" isola só o erro de
reconhecimento do presente.

## Ciclo 5 — C. Como o código funciona (`src/dss/uncertainty/conformal.py`, `scripts/conformal_what.py`)
- `conformal_quantile`: a ⌈(n+1)(1−α)⌉-ésima menor pontuação, obtida com `np.partition` (O(n)).
  Se esse índice passar de n, devolve +∞, e o conjunto é tudo. É o comportamento correto com
  poucos dados.
- **LAC:** `1 − p_y`. O conjunto é `p ≥ 1 − q̂`, uma operação vetorizada sobre (N, C).
- **APS:** `argsort` decrescente → `cumsum` → massa antes de cada classe + `u · p` (sorteio) →
  `put_along_axis` devolve a pontuação à ordem original das classes. Custo O(C log C) por exemplo.
  Com 3806 ações é o passo mais lento (~5 min no total).
- **Experiência A (permutável):** 20 divisões aleatórias **por vídeo** da validação (metade para
  calibrar, metade para testar). Mede cobertura, tamanho, e cobertura em unseen e tail.
- **Experiência B (mudança de distribuição + online):** calibra no conjunto de afinação
  (participantes do treino) e percorre a validação **por vídeo e por ordem temporal**.
  `adaptive_conformal`:
  `α_{t+1} = α_t + γ(α − err_t)`; com `update_calibration=True`, cada pontuação validada entra no
  conjunto de calibração. É o "sistema que aprende com as próprias previsões confirmadas".
- Testes (`tests/test_conformal.py`):
  - o exemplo da lição (n = 9, α = 0,2 → 8.ª pontuação)
  - cobertura de 90% em dados sintéticos permutáveis (30 repetições), para LAC e APS
  - ACI mantém o erro de longo prazo em α, mesmo com uma mudança brusca de distribuição em que a
    calibração estática falha (> 25% de erro)

## D. Leitura dos resultados (detalhe em RESULTS.md)
1. **A garantia verifica-se nos dados reais:** cobertura média de 0,900 com alvo de 90%, para
   verbos, nomes e ações. Isto é [VERIFIED], não uma promessa teórica.
2. **Onde falha:** classes raras (tail). A garantia é *marginal*: com 3806 ações, as raras ficam
   subcobertas (≈ 0,5–0,7). Mostrar isto é honesto e abre trabalho futuro (conformal por grupos).
3. **Ciclo de validação:** calibrado nos participantes do treino, o conformal estático dá
   cobertura **acima** do alvo, o que significa conjuntos maiores do que o preciso. O ACI corrige
   online para exatamente o alvo e **encolhe os conjuntos** (em ações, de ~1270 para ~820 com o
   modelo de objetos). O passo 5 da tua ideia original passa a ter uma garantia matemática.
3b. **Com o modelo completo (rgb + flow + objetos), o erro vai no outro sentido, e é mais grave.**
   Nos nomes, a calibração estática dá cobertura **abaixo** do alvo: 0,865 com alvo de 90% e 0,732
   com alvo de 80%. A garantia **falha de verdade** com participantes novos. O ACI repõe 0,899 e
   0,798, e para isso aumenta os conjuntos (31 → 44 nomes). Nos verbos acontece o contrário
   (sobrecobertura, 0,918), e o ACI encolhe os conjuntos (11,0 → 10,0).
   **Leitura:** a direção do erro da calibração estática depende do modelo e do nível, por isso
   não se pode corrigir com uma margem fixa. O ACI corrige nos dois sentidos, sem saber qual é.
   É o argumento mais forte a favor do "passo 5".
3c. Com o modelo completo, os conjuntos são menores para a mesma cobertura (ações a 90%: 605
   contra 787 com objetos; nomes: 41 contra 54). Um modelo melhor dá conjuntos mais pequenos, com
   a mesma garantia.
4. **Tamanho dos conjuntos de ações:** centenas de elementos para 90%. Num produto, faria sentido
   mostrar o *verbo* e o *nome* com os seus conjuntos (pequenos), não a ação inteira.
