# Estado do projeto — Digital Sixth Sense

Última atualização: 2026-12-20, fim da tarde (ciclos 8–11)

## Desenvolvimento
- Feito e verificado (ciclos 1–6):
  1. dados e protocolo
  2. baselines sem visão
  3. caches de features (obj, rgb, flow)
  4. transformer causal multi-horizonte
  5. fusão reconhecer-depois-transitar
  6. conformal "o quê" com ACI e "quando" com CQR
  7. demo visual (`demo/`, `docs/cycles/07-demo.md`)
  8. pesquisa de hiperparâmetros e ensemble de 5 seeds (issue #1)
  9. caixas de objetos com OWLv2 na demo (issue #2)
  10. furtos e anomalias em câmaras (UCF-Crime), alarme conformal por horário (issue #3)
  11. demo de câmaras com vídeos reais (`demo/cctv.html`, issue #4)
- Testes: `.venv/bin/python -m pytest`, 49 verdes.
- Pipeline completo: `scripts/overnight.sh` (registo em `logs/overnight.log`).
- Resultados: `docs/RESULTS.md`, gerado automaticamente. Figuras: `docs/figures/`.
- Bugs conhecidos: nenhum aberto. Os bugs corrigidos estão nos documentos dos ciclos.
- Git: repositório privado `barbosaz1/digital-sixth-sense`, conta do utilizador. Fluxo: issue → ramo →
  PR → merge local (o merge pelo GitHub punha o email privado nos commits). Aberta: issue #5
  (features Omnivore, bloqueada).
- Dados: 223 GB de LMDB no NVMe. Podem ir para o SSD de arquivo (só mover, ~1,5 h por USB 2.0).

## Aprendizagem
- Lições escritas: 01–12 (`docs/lessons/`). O utilizador ainda não leu as lições 02–12.
- Avaliação: um único exame final, secreto, com tempo, 0–200. Nenhuma pergunta foi escrita ou
  guardada.

## Investigação
- Hipóteses H1–H4: ver `docs/RESEARCH_LOG.md`. H1, H2 e H3 apoiadas; H4 ("quando" estreito)
  não apoiada.
- Pesquisa dirigida de novidade: nada encontrado que junte conformal e antecipação de ações.
  Ainda falta o Scholar e a leitura dos PDFs próximos antes de afirmar novidade.

## Aplicação (ciclo 12, issue #10)
- `./start_app.sh` → http://127.0.0.1:8770. Guia: `docs/APP.md`. Estado em `data/app/` (fora do git).
- Câmaras de demonstração já adicionadas (vídeos de teste em ciclo): Loja · Caixa, Entrada, Armazém,
  Rua. Podem ser removidas na página Câmaras.
- Falta testar com uma câmara IP real, uma webcam real e no Windows.

## Próxima sessão (decisões do utilizador)
1. Ler as lições 02–12 e os documentos dos ciclos. Perguntar o que não estiver claro.
2. Ver as demos: `.venv/bin/python scripts/serve_demo.py` → http://127.0.0.1:8765 (cozinha) e
   /cctv.html (câmaras).
3. Escolher a direção seguinte:
   - (a) reduzir o viés de cena no UCF-Crime (por exemplo, normalizar o score pela própria câmara)
   - (b) features melhores para o EK-100 (issue #5, quando o servidor do KIT voltar)
   - (c) conformal por grupos para as classes raras
4. Decidir se as referências antigas dos PRs #6 e #7 no GitHub devem ser apagadas (pedido ao suporte
   do GitHub).
