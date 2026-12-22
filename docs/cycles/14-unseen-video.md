# Ciclos 13 e 14 — Vídeos nunca vistos e o que vem a seguir (issues #12, #13)

Lição: `docs/lessons/14-unseen-video.md`. Diário completo, com tudo o que falhou: `docs/RESEARCH_LOG.md`.
Código escrito pela IA; o objetivo e as autorizações de download são do utilizador.

## Como correr
```bash
.venv/bin/python scripts/ucf_text_prompts.py                  # prompts de texto do CLIP
scripts/ucf_lab_queue.sh configs/lab/release.txt 1            # as 10 redes do modelo final
.venv/bin/python scripts/build_app_model.py                   # junta-as para a aplicação (45,5 MB)
.venv/bin/python scripts/validate_app_features.py             # 50 vídeos em bruto
```

## A ideia que ficou
1. O CLIP, sem treino, já separa "crime" de "normal" por texto. A rede **parte dessa resposta** (cabeça a zeros)
   e só aprende a correção (`--zs-anchor`).
2. Recebe também a semelhança da imagem com 16 frases (`--text`).
3. O modelo final é a média de 10 redes: 5 com treino longo e 5 com 8 épocas. As curtas generalizam melhor,
   as longas são melhores em furtos.

## Protocolo
- Escolhas (incluindo a época de cada rede): 90 vídeos `dev` do UCF-Crime e o XD-Violence.
- A escolha foi escrita no diário **antes** de ler os 200 vídeos `final`, uma única vez (`scripts/final_eval.py`).

- Reserva: o ciclo 10 já tinha sido medido no teste oficial inteiro, por isso os 200 vídeos não são totalmente
  virgens. Nenhuma escolha dos ciclos 13–14 os usou.

## Resultados
| | Modelo anterior (ciclo 10) | Modelo final |
|---|---|---|
| UCF-Crime final, 200 vídeos: AUC | 0,882 (IC 95% 0,818–0,930) | 0,881 (0,820–0,924) |
| UCF-Crime final: furtos, AUC | 0,956 | 0,949 |
| UCF-Crime final: AUC só nos vídeos anómalos | 0,670 | 0,684 |
| UCF-Crime final: AP | 0,262 | 0,278 |
| XD-Violence, 800 vídeos, sem treinar lá: AUC | 0,779 * | **0,849** |
| XD-Violence: AP | 0,403 * | **0,603** |

\* mesma arquitetura e entradas do ciclo 10, 3 sementes treinadas no laboratório do ciclo 13.

- **No UCF-Crime não há ganho.** Diferença de AUC: −0,002, IC 95% emparelhado −0,017 a +0,015.
- **Fora de casa há.** Mas o XD-Violence serviu para escolher (o número de épocas veio de lá), por isso 0,849 é
  otimista. Falta confirmar num conjunto nunca usado.
- Comparação publicada no mesmo teste: ABD-CLIP, AUC 0,811 e AP 0,527. Ficamos acima, com a reserva anterior.
- Nos 290 vídeos do teste oficial: AUC 0,853 (90 deles serviram para escolher). O VadCLIP tem 0,880 com os mesmos
  features, mas vê o vídeo inteiro. O 0,881 acima é noutro subconjunto: **não** se compara com esse número.
- Alarmes falsos em janelas normais de 60 s (final): 0,032 / 0,046 / 0,184 para α de 0,02 / 0,05 / 0,20.

## Prever o que vem a seguir: ainda fraco
- Próximo evento (frases do UCA, dev): acerta à primeira 20,4% / 19,0% / 17,0% a 2 / 5 / 10 s. O acaso dá
  15,0% / 14,9% / 14,0%, e reconhecer só o presente dá 20,1% / 18,7% / 16,5%. Quase todo o ganho é ver o presente.
- Aviso antes da anomalia, dentro do mesmo vídeo (final, 5 s antes): AUC 0,553; o modelo anterior dava 0,585.
  Ambos perto do acaso (0,5).
- Por isso nada disto está na aplicação.

## Na aplicação (50 vídeos em bruto, `results/cycle14_app_features.json`)
| | Ciclo 12 | Agora |
|---|---|---|
| correlação dos scores com as features originais (mediana) | 0,969 | 0,969 |
| furtos com alarme no evento: aberto / a fechar / fechado, de 44 | 33 / 34 / 37 | 31 / 33 / 36 |
| tempo em alarme nos 6 vídeos normais, fechado | 0,044 | 0,001 |

O modelo novo é mais calmo e perde 1 a 2 furtos em 44. Com 6 vídeos normais, isto é um indício, não uma prova.

## O que não resultou
Memória da câmara (melhor no UCF, 0,782 no dev, pior no XD, 0,722), memória multi-escala, reinício nos cortes de
plano, professor não causal, cabeças de antecipação, média dos pesos.
