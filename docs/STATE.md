# Estado do projeto — Digital Sixth Sense

Última atualização: 2026-12-20, tarde (ciclo 7: demo)

## Desenvolvimento
- Feito e verificado (ciclos 1–6):
  1. dados e protocolo
  2. baselines sem visão
  3. caches de features (obj, rgb, flow)
  4. transformer causal multi-horizonte
  5. fusão reconhecer-depois-transitar
  6. conformal "o quê" com ACI e "quando" com CQR
  7. demo visual (`demo/`, `docs/cycles/07-demo.md`)
- Testes: `.venv/bin/python -m pytest`, 31 verdes.
- Pipeline completo: `scripts/overnight.sh` (registo em `logs/overnight.log`).
- Resultados: `docs/RESULTS.md`, gerado automaticamente. Figuras: `docs/figures/`.
- Bugs conhecidos: nenhum aberto. Os bugs corrigidos estão nos documentos dos ciclos.
- Sem git ainda (por decidir com o utilizador).
- Dados: 223 GB de LMDB no NVMe. Podem ir para o SSD de arquivo (só mover, ~1,5 h por USB 2.0).

## Aprendizagem
- Lições escritas: 01–07 (`docs/lessons/`). O utilizador ainda não leu as lições 02–07.
- Avaliação: um único exame final, secreto, com tempo, 0–200. Nenhuma pergunta foi escrita ou
  guardada.

## Investigação
- Hipóteses H1–H4: ver `docs/RESEARCH_LOG.md`. H1, H2 e H3 apoiadas; H4 ("quando" estreito)
  não apoiada.
- Pesquisa dirigida de novidade: nada encontrado que junte conformal e antecipação de ações.
  Ainda falta o Scholar e a leitura dos PDFs próximos antes de afirmar novidade.

## Próxima sessão (decisões do utilizador)
1. Ler as lições 02–06 e os documentos dos ciclos. Perguntar o que não estiver claro.
2. Ver a demo: `.venv/bin/python scripts/serve_demo.py` → http://127.0.0.1:8765
3. Escolher a direção do próximo ciclo:
   - (a) conformal por grupos para as classes raras
   - (b) "quando" com features a mais fps
   - (c) features melhores (por exemplo, um backbone de vídeo moderno), para nos aproximarmos do
     estado da arte em verbos
4. Decidir sobre o git e sobre mover os dados brutos para o SSD.
