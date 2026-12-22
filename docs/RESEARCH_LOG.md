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

## 2026-12-20 — Ciclo 13: estado da arte em CCTV, limites e o que inventamos (12 pesquisas web, só resumos)
Os números são os que cada artigo diz de si próprio (não verificados), em protocolos diferentes.

**O que existe (UCF-Crime, AUC por frame, todos offline: veem o vídeo inteiro)**
- VadCLIP 88,0 (os mesmos features CLIP que nós usamos). Sucessores com CLIP: STPrompt 88,1,
  VadCLIP++ 88,1, LAP 88,9, CLARA 89,1. Ganhos típicos de +0,5 a +1,5 pontos.
- GS-MoE (ICCV 2025) 91,6: um especialista por classe + "Gaussian splatting" temporal (gaussianas
  à volta dos picos dão alvos densos). Falha em ações subtis como o shoplifting. 9,6 FPS.
- Com LLM/VLM: Holmes-VAU 89,0 (treinado), VERA 85,6–86,6, LAVAD 80,3 (sem treino). Lentos.
- Online: REWARD (WACV 2024) 86,9 com decisão a cada 6,4 s. É o mais perto do nosso caso.
- Antecipação: VAA (Cao et al., NWPU Campus) e Uni-DSM (arXiv 2610.11149, score matching). Em
  acidentes de trânsito: perda exponencial (Jain), AdaLEA, tempo-até-acidente. Ninguém faz
  antecipação com supervisão fraca em UCF-Crime.
- Avaliação: uma auditoria (arXiv 2608.11985) mostra que o AUC global de UCF-Crime é inflacionado
  pelo viés de cena e que diferenças de ~0,5 pontos não querem dizer nada. Outros trabalhos
  propõem métricas por vídeo e com latência (LaAP, arXiv 2505.19022).

**Os nossos fatores limitantes (medidos ou evidentes)**
1. Causalidade: o modelo ao vivo não vê o futuro. Os 88–92 da literatura são offline.
2. Viés de cena: o AUC "só anómalos" (0,57–0,61) é muito pior que o global (0,77–0,84). O modelo
   distingue câmaras mais do que momentos.
3. Supervisão fraca: o MIL só treina os top-k trechos. O resto do vídeo anómalo não tem alvo.
4. Extrator fixo: só temos os features CLIP B/16 do VadCLIP. Só há 50 vídeos de teste em bruto,
   por isso não dá para trocar de extrator sem descarregar ~100 GB.
5. Ruído de avaliação: o dev tem 90 vídeos e o AUC varia ±0,015 entre épocas da mesma corrida.
   Escolher a época no dev infla o número.
6. Antecipação sem etiquetas: não há anotação do "antes".

**O que criamos ou transformamos (a testar no dev)**
- *Normalização de cena causal* (x_t − EMA do passado), e a versão multi-escala (memória rápida +
  lenta). Ataca o limite 2 sem ver o futuro.
- *Professor não-causal com validação cruzada → aluno causal*. O professor vê o futuro e dá
  pontuações densas, mas só a vídeos que não viu no treino (2 metades). Ataca os limites 1 e 3:
  o aluno aprende "o que um modelo que vê o futuro diria agora".
- *Antecipação como risco (hazard) discreto*: os alvos vêm do futuro do professor,
  y_H(t) = max p_prof em (t, t+H]. P(≤5 s) ≤ P(≤10 s) por construção. Junta as ideias de
  tempo-até-acidente à supervisão fraca. Ataca o limite 6.
- *Média dos pesos (EMA)*: modelos mais estáveis, menos dependentes da escolha da época (limite 5).
- Avaliação honesta: antecipação medida *dentro do mesmo vídeo* (cancela a cena) e conformal por
  período para os alarmes.

**Já testado e descartado**: ajustar a pontuação pela média do passado da própria câmara (no teste,
sem etiquetas). AUC dev 0,768 → 0,73–0,76. Muitos vídeos começam já durante a anomalia, por isso o
passado não serve de referência limpa.
Fontes: arXiv 2508.06318, 2308.11681, 2408.05905, 2412.06171, 2412.01095, 2404.01014,
2610.11149, 2608.11985, 2505.19022, 1804.02675; WACV 2024 "Real-Time Weakly Supervised VAD".

## 2026-12-21 — Ciclo 14: o sixth sense nas câmaras (prever o que vem a seguir, não só anomalias)
Pedido do utilizador: além das anomalias e do comportamento estranho, prever o que vai acontecer a seguir,
mesmo em cenas normais, e ser medido contra a concorrência em vídeos nunca vistos.

**O que existe**
- Previsão do próximo evento com linguagem: NEP/FutureBench (arXiv 2505.22457), Future-L1
  (arXiv 2606.05769). São de vídeo geral, não de CCTV, e usam LLMs grandes.
- Modelos do mundo em espaço latente: V-JEPA 2 (arXiv 2506.09985, 39,7 R@5 a antecipar ações em
  EPIC-KITCHENS), ThinkJEPA, "Frozen Forecasting" (arXiv 2507.13942).
- Antecipação de anomalias com V-JEPA 2: "Latent Clarity" (arXiv 2607.03558, um só autor): AUC por
  frame em UCF-Crime de 0,628; shoplifting e burglary ficam ao nível do acaso.
- Surpresa como sinal: Itti & Baldi; "Dreamcatcher" (arXiv 2611.31765): erro de previsão no espaço
  de features = surpresa.
- Poses: STG-NF (ICCV 2023), normalizing flows sobre esqueletos, sem aparência (menos viés de cena).
- VLMs comerciais em vigilância (arXiv 2603.04727): dizem "normal" quase sempre (recall baixo).
- Comercial: Avigilon, Verkada e Ambient.ai não publicam números comparáveis. A Vaak (furtos
  "antes de acontecerem") diz ter 81% de precisão, mas o número não foi verificado e não há método
  publicado. Não dá para comparar a sério. O que dá para comparar são os benchmarks públicos.
- Dados: UCA (CVPR 2024, Apache-2.0): 23 542 frases com tempos para 1854 vídeos do UCF-Crime,
  incluindo eventos normais. **Não encontrei ninguém a usar o UCA para prever o próximo evento.**
  [HYPOTHESIS] Isto é um benchmark novo: "qual destas frases vai ser verdade daqui a H segundos?".
- Generalização: treinar no UCF e testar no XD-Violence sem treinar lá (RefineVAD, CDL ECCV 2024).

**O que construímos (ciclo 14)**
- Modelo do mundo causal no espaço CLIP (`scripts/ucf_world.py`). Primeira descoberta: a cena
  daqui a 2–10 s tem cosseno 0,98 com o presente. Um modelo que prevê o futuro "do zero" perde
  para "copiar o presente" (0,52 contra 0,98). Por isso a previsão passou a ser um **resíduo** sobre
  uma âncora (o passado recente para a imagem, o frame atual para o texto). Antes de treinar, o
  modelo é exatamente o baseline "copiar o presente" e só pode aprender a melhorá-lo.
- Texto: as cabeças partem do CLIP zero-shot e aprendem a correção, com negativos difíceis da
  mesma câmara (as outras frases do mesmo vídeo).
- Surpresa = 1 − cos(previsto há H s, o que veio). Não usa etiquetas e serve como sinal de
  "comportamento estranho".
- Benchmark XD-Violence (features de teste do VadCLIP, 1,33 GB): nada do XD é usado para treinar,
  escolher ou calibrar.

## 2026-12-21 — Ciclo 14: resultados (UCF dev, XD-Violence nunca visto, próximo evento)
Todas as escolhas no dev do UCF. O XD-Violence (800 vídeos de teste) nunca serve para treinar.
Médias de 3 sementes, salvo indicação.

**Deteção (AUC por frame)**

| Modelo | UCF dev | XD AUC | XD AP | Nota |
|---|---|---|---|---|
| base (TCN causal) | 0,762 ± 0,004 | 0,759 (0,73–0,80) | 0,39 | a variância entre sementes no XD é enorme |
| scene225 (memória da câmara) | **0,782 ± 0,002** | 0,722 | 0,36 | melhor no UCF, pior no XD |
| text (semelhança a prompts) | 0,763 ± 0,004 | **0,808** | 0,43 | igual no UCF, melhor no XD |
| CLIP zero-shot (sem treino) | 0,735 | 0,752 | **0,486** | melhor AP e AUC por vídeo (0,88) no XD |
| ensemble text + zero-shot | 0,759 | **0,823** | 0,481 | |
| ensemble scene + zero-shot | **0,786** | 0,743 | 0,40 | |

- **A memória da câmara não generaliza para clips curtos.** No XD, 37% dos vídeos violentos começam
  com a violência nos primeiros 3 s (UCF: 9%). A memória não tem "normal" com que comparar. Testei
  duas correções, as duas negativas: (1) reiniciar a memória nos cortes de plano (o XD tem um corte em
  16% dos snippets, o UCF em 0,4%), que não mudou o XD e custou 0,015 no UCF; (2) dar peso à memória só
  depois de aquecer, w(t) = min(1, t/T), que também não chegou ao modelo de texto. Conclusão: numa
  câmara real (horas de vídeo normal) a memória ajuda; para um clip solto, nunca visto, não.
- **O CLIP zero-shot é um piso forte.** Sem treino nenhum tem a melhor AP no XD e, no UCF, separa
  melhor os momentos dentro dos vídeos anómalos (0,64 contra 0,58). Os nossos modelos treinados
  ganham por usar o contexto, mas perdem parte do que o CLIP já sabia. Juntar os dois ajuda no XD.
- Não confirmado: aluno de um professor não causal (0,779, sem ganho), cabeça de antecipação
  monótona (pre5 0,58, pior do que o próprio score), EMA de pesos (0,765), texto + memória (0,769).
- Comparação com a literatura no mesmo teste (treinar no UCF, testar no XD sem afinar):
  ABD-CLIP (Springer 2026, tabela 9): AUC 0,811, AP 0,527. Nós (text + zero-shot, causal, em direto):
  AUC **0,823**, AP 0,481. Ganhamos em AUC e perdemos em AP. O RefineVAD diz 77,6 de AP na página do
  projeto, mas não encontrei esse número no artigo nem o protocolo exato; não o uso para comparar até
  o confirmar. [HYPOTHESIS] Os modelos offline (veem o vídeo todo) têm vantagem sobre nós em AP.

**Sixth sense: prever o próximo evento (UCA, dev, R@1 dentro do vídeo, só nas transições)**

| Horizonte | Acaso | CLIP zero-shot do presente | Presente aprendido | Modelo do mundo |
|---|---|---|---|---|
| 2 s | 0,150 | 0,180 | 0,201 | **0,204** |
| 5 s | 0,149 | 0,161 | 0,187 | **0,190** |
| 10 s | 0,140 | 0,129 | 0,165 | **0,170** |

- O modelo do mundo acerta a frase do próximo evento acima do acaso (+5 pontos a 2 s, +3 a 10 s).
  Mas quase todo o ganho vem de ler melhor o presente; a parte "futura" junta só +0,3 a +0,5 pontos.
  É um resultado honesto e modesto.
- Surpresa (erro de previsão) como detetor: AUC 0,58–0,61 no UCF dev e ~0,5 no XD (inútil lá, porque
  os filmes têm cortes e tudo é "surpreendente"). Não chega para ser um detetor sozinho.

### Ronda 6 (2026-12-22): partir do CLIP zero-shot e aprender só a correção
O logit de anomalia começa exatamente no logit zero-shot (cabeça da rede a zeros, `--zs-anchor`).
3 sementes; média ± desvio-padrão da tabela do laboratório (dev) e média simples (XD).

| Modelo | UCF dev AUC | dev só anómalos | dev AP | XD AUC | XD AP |
|---|---|---|---|---|---|
| text (sem âncora) | 0,763 ± 0,004 | 0,548 | 0,242 | 0,808 | 0,427 |
| zs (âncora) | 0,779 ± 0,004 | 0,591 | 0,285 | 0,788 | 0,427 |
| **zs_text (âncora + texto)** | 0,777 ± 0,008 | 0,608 | 0,298 | **0,831** | **0,539** |
| conjunto das 3 sementes zs_text | 0,783 | 0,613 | — | **0,849** | **0,598** |
| zs_text + scene225 (conjuntos) | **0,792** | 0,609 | — | 0,817 | 0,528 |

- É a primeira ideia que melhora os dois testes ao mesmo tempo. Custa em furtos (dev 0,805 contra 0,831).
- **Cuidado com o AP do XD:** por semente é 0,497 / 0,509 / 0,611. A semente 2 puxa a média e parou na
  época 3. Sem ela, o conjunto dá AUC 0,827 e AP 0,506. A ronda 7 testa se é sorte ou se treinar menos
  generaliza melhor.
- Contra o ABD-CLIP (AUC 0,811, AP 0,527): em AUC as 3 sementes ganham; em AP só a semente 2 e os
  conjuntos que a incluem ganham. Ainda não se pode dizer que ganhamos em AP.
- O XD já foi visto muitas vezes e a pergunta da ronda 7 nasceu dele: já não é um teste totalmente limpo.
  Antes de uma afirmação final é preciso outro conjunto de dados nunca usado.
- Rondas 5/6 estiveram presas 11 h (memória partilhada cheia); corrigido com prefetch 1 e timeout.

### Ronda 7 e resto da ronda 5 (2026-12-22): treinar menos generaliza melhor
5 sementes por modelo (scene4x: 3). Média ± desvio-padrão por semente.

| Modelo | UCF dev AUC | dev furtos | XD AUC | XD AP |
|---|---|---|---|---|
| zs_text (30 épocas, melhor época no tune) | 0,774 ± 0,008 | 0,819 | 0,820 ± 0,016 | 0,508 ± 0,058 |
| zs_text_e4 (4 épocas) | 0,748 ± 0,002 | 0,707 | 0,815 ± 0,008 | 0,563 ± 0,014 |
| **zs_text_e8 (8 épocas)** | 0,761 ± 0,003 | 0,752 | **0,842 ± 0,011** | **0,604 ± 0,022** |
| conjunto e8 ×5 | 0,763 | 0,755 | 0,845 | 0,610 |
| conjunto e8 ×5 + zs_text ×5 | 0,780 | 0,824 | **0,846** | 0,593 |
| conjunto e8 ×5 + scene225 ×3 | **0,794** | 0,860 | 0,802 | 0,544 |
| scene4x | 0,771 ± 0,005 | 0,875 | — | — |

- **Correção à ronda 6:** com 5 sementes, zs_text dá XD 0,820 / 0,508, e não 0,831 / 0,539. As 3 primeiras
  sementes foram favoráveis.
- A semente 2 não foi só sorte: com 8 épocas, as 5 sementes ficam acima do ABD-CLIP (0,811 / 0,527) nas duas
  medidas (AUC 0,825 a 0,858; AP 0,576 a 0,633).
- Há uma troca: treinar menos ajuda em vídeos nunca vistos e piora no UCF, sobretudo nos furtos.
- Memória multi-escala (scene4x) não ganha à memória simples (0,771 contra 0,782). Rejeitada.
- **Cuidado:** o número de épocas foi escolhido a olhar para o XD. Falta confirmar num conjunto nunca usado.

### Escolha do modelo final (2026-12-22, escrita ANTES de ler o teste final)
- Modelo: média simples das probabilidades de 10 redes, zs_text (sementes 0–4) + zs_text_e8 (sementes 0–4).
- Porquê: dev AUC 0,780, furtos 0,816; XD 0,849 / 0,603. É o mais equilibrado. e8 + scene225 tem o melhor dev
  (0,794), mas o XD cai para 0,802, e a app vai ver câmaras que o modelo nunca viu.
- O que se lê uma vez: os 200 vídeos `final`, com a comparação emparelhada contra o modelo atual da app
  (ciclo 10, 3 sementes). Script: `scripts/final_eval.py`. Seja qual for o resultado, fica publicado.

### Teste final (2026-12-22, lido uma vez)
UCF-Crime, 200 vídeos: modelo final 0,881, modelo do ciclo 10 0,882 (diferença: IC 95% −0,017 a +0,015). **Empate.**
O ganho do ciclo 14 está só em vídeos de outro tipo (XD: 0,779 → 0,849). O modelo novo vai para a aplicação porque ela
vai ver câmaras que o modelo nunca viu. Tabela completa: `docs/cycles/14-unseen-video.md`.
