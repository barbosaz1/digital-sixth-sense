# Registo de investigação

## 2026-12-19 — Fase 0, pesquisa inicial
- 12 pesquisas web, lidos resumos e excertos (não os PDFs). Tabela completa em `docs/phase0/related_work.md`.
- Lacunas: G1 (conformal na antecipação de ações), G2 (intervalo conformal para o "quando"),
  G3 (os grafos de antecipação já existem: não é novidade), G4 (física: os modelos ficam abaixo
  dos humanos), G5 (ACI não usado em antecipação de ações).
- Hipótese de novidade revista [HYPOTHESIS]: antecipação calibrada de "o quê" e "quando", com
  recalibração online.
- Experiências: nenhuma.
- A fazer: pesquisa dirigida ("conformal action anticipation", "conformal time-to-contact")
  antes de qualquer afirmação "to our knowledge".

## 2026-12-20 — Experiências da noite (ciclos 1–6)
- Todos os números: `docs/RESULTS.md` (gerado a partir de `results/*.json`).
- Hipótese H1 (reconhecer o presente explica grande parte da antecipação): **apoiada** pelo
  Markov com contexto verdadeiro (nome 30,8 / ação 14,0, igual ao RU-LSTM). O controlo baralhado
  cai para o acaso.
- H2 (conformal dá cobertura válida na antecipação): **apoiada** em condições permutáveis
  (0,900 ± 0,01). Falha nas classes raras (cobertura ≈ 0,5–0,7).
- H3 (o ACI corrige a mudança de participantes): **apoiada**. Estático: cobertura 0,93, conjuntos
  grandes. ACI: 0,900, conjuntos menores.
- H4 (o vídeo dá intervalos de "quando" muito mais estreitos): **não apoiada**. A largura quase
  não muda face ao marginal. O vídeo só ganha a ordenar a iminência (AUROC 0,66 vs 0,61).

## 2026-12-20 — Pesquisa dirigida de novidade (5 pesquisas web, só resumos)
- Procurei: "conformal" + "action anticipation" / "egocentric" / "EPIC-KITCHENS" / "time to
  contact" / "adaptive conformal inference". **Não apareceu nenhum trabalho com conformal
  prediction aplicado à antecipação de ações egocêntrica**, nem ACI em streams de vídeo de ações.
- Trabalho próximo que encontrei (tem de ser citado):
  - Conformal para *reconhecimento* de ações com VLMs, arXiv 2502.06631.
  - Conformal para *trajetórias* de instrumentos cirúrgicos (forecasting), arXiv 2503.04191.
  - Conformal para *temporal grounding* em vídeo, arXiv 2608.07434, que também nota a falha sob
    mudança de distribuição.
  - Conformal em movimento humano / robótica: arXiv 2502.06221 (ICP, recalibração online),
    2604.15221, 2611.41122.
  - Incerteza na antecipação sem conformal: arXiv 2404.18648 (método não verificado).
  - O "quando" já existe como *time-to-contact* no Ego4D Short-Term Anticipation (arXiv
    2110.07058), mas sem intervalos com garantia.
- Conclusão [HYPOTHESIS]: "conformal + ACI para o quê e o quando na antecipação de ações"
  parece por explorar. **Ainda não se pode escrever "to our knowledge"**: faltam uma pesquisa no
  Google Scholar e no Semantic Scholar e a leitura dos PDFs mais próximos (2608.07434,
  2503.04191, 2404.18648).

## 2026-12-20 — Ciclo 7 (demo): uma observação de método
- O ACI com feedback **atrasado** e previsões **correlacionadas** (4 Hz, a mesma ação-alvo durante
  vários segundos) é instável se der um passo por previsão: os erros chegam em rajadas e o α oscila
  até conjuntos triviais (todos os 97 verbos).
- Uma atualização por **evento confirmado**, com o erro médio, estabiliza-o (α entre 0,05 e 0,15).
- Isto é um ponto real para o artigo, porque um sistema em streaming tem sempre feedback atrasado
  e correlacionado. Literatura a procurar: ACI com feedback atrasado; conformal para séries
  dependentes (por exemplo, "conformal PID control", "online conformal with delayed feedback").
  [HYPOTHESIS] Uma variante formal com garantia de longo prazo por evento é uma contribuição
  possível.
