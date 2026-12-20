# Ciclo 10 — Furtos, assaltos e anomalias em câmaras de segurança (issue #3)

Lição: `docs/lessons/10-cctv-anomaly-and-alarms.md`. Código escrito pela IA. Decisões do utilizador:
usar as features CLIP do UCF-Crime (e alguns vídeos só para a demo), e tratar a hora do dia como um
**contexto configurável** e não aprendido.

## Como correr
```bash
# features (13,0 GB, OneDrive dos autores do VadCLIP) + listas e anotações (repositório VadCLIP, Apache-2.0)
#   -> data/raw/ucf_crime/UCFClipFeatures/<Classe>/<video>__<recorte>.npy
#   -> data/raw/ucf_crime/vadclip_repo/list/
for s in 0 1 2; do .venv/bin/python scripts/train_ucf.py --seed $s; done   # ~9 min cada
.venv/bin/python scripts/analyze_ucf.py --seeds 0 1 2                        # resumo + figura
```

## B. O que foi implementado
- `src/dss/surveillance/ucf.py`: listas, divisões (train / tune / cal) e verdade ao nível do frame,
  com a mesma convenção do `make_gt_ucf.py` do VadCLIP.
- `src/dss/surveillance/model.py`: TCN causal (5 blocos, dilatações 1–16, campo recetivo 63 snippets
  ≈ 34 s), cabeça de anomalia e cabeça de classe, perdas MIL (top-k, suavidade, esparsidade).
- `src/dss/surveillance/alarm.py`: média móvel causal, máximos por janela de 1 min, limiar conformal,
  horário configurável (`configs/store_hours.json`).
- `src/dss/eval/metrics.py`: `roc_auc` e `average_precision` próprios (sem instalar o scikit-learn),
  com testes contra os valores de exemplo do scikit-learn.
- `scripts/train_ucf.py`: treino, escolha da época na divisão tune, calibração e relatório.
- `tests/test_surveillance.py`: causalidade, padding ignorado na perda, convenção da verdade,
  taxa de alarme conformal, horário.

## C. Decisões
- **Divisões:** só a partir da lista de TREINO oficial (seed 0, ao nível do vídeo): tune = 10% dos
  normais e 10% dos anormais (escolher a época pela AUC ao nível do vídeo, a única coisa que as
  etiquetas fracas permitem medir); cal = 15% dos normais (só para o limiar). O teste oficial só serve
  para reportar.
- **Sem cortar vídeos anormais no treino:** um corte podia deixar a anomalia de fora e a etiqueta ficava
  errada. Vídeos anormais com mais de 2048 snippets são subamostrados; os normais são cortados (qualquer
  pedaço de um vídeo normal continua normal).
- **Recortes:** no treino, um dos 10 recortes espaciais à sorte por época (aumento de dados). No teste,
  o recorte 0, como nas listas oficiais.
- **Score com média móvel de 3 snippets (1,6 s), só para trás.**
- **Janela de calibração de 60 s:** a pergunta prática é "quantos minutos normais por hora dão alarme?".

## D. Resultados (teste oficial, 290 vídeos, 3 seeds, média ± desvio)
Treino: ~8,5 min por seed. Melhor época (afinação) 10, 5 e 11; AUC por vídeo na afinação ≈ 0,98.

| Métrica | Valor |
|---|---|
| AUC por frame (métrica padrão) | **0,838 ± 0,012** |
| AP por frame | 0,236 ± 0,023 |
| AUC só nos vídeos anormais (saber *quando*) | 0,609 ± 0,022 |
| AUC família furto (+ vídeos normais) | **0,922 ± 0,008** |
| Burglary / Robbery / Shoplifting / Stealing | 0,961 / 0,978 / 0,888 / 0,994 |
| Classe certa entre 13 (vídeos anormais) | 0,42 ± 0,02 (ao acaso: 0,08) |
| Vídeo de furto reconhecido como "família furto" | 0,87 ± 0,07 |

**Contexto:** o VadCLIP, com as mesmas features mas a ver o vídeo todo (passado e futuro), reporta
0,880. O nosso modelo só vê o passado. A diferença (~4 pontos) é o preço de funcionar ao vivo.

### Alarme conformal: falsos alarmes prometidos vs medidos (vídeos normais de teste, 6 h)
| α (orçamento) | minutos normais com alarme | alarmes / hora | anomalias detetadas durante o evento | furtos detetados |
|---|---|---|---|---|
| 0,01 | 0,016 ± 0,011 | 1,3 | 0,65 | 0,61 |
| 0,02 (loja aberta) | 0,030 ± 0,007 | 3,2 | 0,72 | 0,69 |
| 0,05 (a fechar) | 0,053 ± 0,017 | 7,4 | 0,77 | 0,75 |
| 0,10 | 0,081 ± 0,026 | 11,1 | 0,84 | 0,80 |
| 0,20 (fechada) | 0,179 ± 0,030 | 22,4 | 0,93 | 0,89 |

A taxa medida acompanha o orçamento. Nos α pequenos fica um pouco acima (0,016 para 0,01; 0,030
para 0,02): os normais de teste não são exatamente iguais aos normais de calibração, e os minutos do
mesmo vídeo estão correlacionados. Para uma loja real, a calibração teria de usar vídeo normal da
própria câmara.

### O que o modelo deteta de facto (`scripts/analyze_ucf.py`)
- **Viés de cena:** a parte dos vídeos anormais **mais de 20 s antes** do início anotado já tem score
  mais alto do que os vídeos normais (AUC 0,93 ± 0,01). O modelo reconhece em parte "um vídeo do tipo
  crime" (fonte, câmara, local). Por isso, "alarme antes do início" medido contra vídeos normais **não**
  é aviso antecipado, e não o reportamos como tal. A AUC só nos vídeos anormais (0,61) confirma que
  localizar o momento é a parte difícil.
- **Precursores, dentro do mesmo vídeo** (remove o viés de cena; 21 vídeos de furto e 59 de todas as
  classes com ≥ 30 s antes do início):
  - furto/assalto: os últimos 10 s antes do início têm score maior do que o início do mesmo vídeo em
    78% ± 12% dos vídeos (score médio 0,43 → 0,59 → 0,66 durante). Teste do sinal: p entre 0,0001 e
    0,095 conforme a seed.
  - todas as classes: só 62% ± 4% (0,52 → 0,58 → 0,70).
  - Na figura, a curva do furto começa a subir ~12 s antes do início anotado; a de todas as anomalias
    só sobe no início.

![perfil](../figures/ucf_onset_profile.png)

Leitura honesta: há um sinal de **aviso antecipado nos furtos**. Seria compatível com o comportamento
antes de um furto (aproximar-se, olhar à volta, mexer nas prateleiras), mas ainda não o verificámos a
olhar para os vídeos (fica para a demo da issue #4). Além disso, são
21 vídeos, o resultado varia com a seed, e o "início" anotado pode estar marcado tarde. É uma pista,
não uma conclusão.

## E. Limites e próximo passo
- Só 290 vídeos de teste, 44 da família furto: os números por classe têm muita variância.
- O viés de cena do UCF-Crime afeta todos os métodos neste dataset, não só o nosso.
- A classificação em 13 classes é fraca (0,42): Shoplifting confunde-se com Robbery. Para o alarme,
  "furto vs outra coisa" (0,75) é o que importa.
- Próximo passo (issue #4): demo com vídeos reais de teste, score ao vivo, alarme pelo horário e caixas
  de objetos.
