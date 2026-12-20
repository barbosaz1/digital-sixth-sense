# Fase 0 — Estado da arte (related work)

Pesquisa feita a 2026-12-19 pela IA (12 pesquisas web). **Nível de verificação:** foram lidos
resumos e excertos, não os artigos completos. Por isso, todas as entradas estão marcadas
[FROM LITERATURE – abstract]. Antes de citar números de um artigo no relatório final, é preciso
ler o PDF. As entradas marcadas *(memória)* vêm do conhecimento da IA e ainda não têm link
confirmado nesta pesquisa.

## 1. Antecipação de ações humanas (o que a pessoa vai fazer a seguir)

| Trabalho | Ano · venue | Ideia principal | Porque nos interessa | Link |
|---|---|---|---|---|
| RU-LSTM (Furnari & Farinella) | ICCV 2019 / TPAMI 2020 | Duas LSTM: uma "resume" o passado, outra "desenrola" o futuro; funde RGB, fluxo ótico e objetos | Baseline clássico; **disponibiliza features pré-extraídas do EPIC-KITCHENS-100** (RGB, flow, obj) | [arXiv 1905.09035](https://arxiv.org/pdf/1905.09035) · [código](https://github.com/antoninofurnari/rulstm) |
| AVT — Anticipative Video Transformer (Girdhar & Grauman) | ICCV 2021 | Transformer com atenção causal que prevê a feature do frame seguinte | Baseline transformer; ganhou o desafio EK-100 de 2021 | [arXiv 2106.02036](https://arxiv.org/pdf/2106.02036.pdf) |
| AFFT (Zhong et al.) | 2022 | Fusão de várias modalidades a meio da rede | Mostra que fundir modalidades ajuda | [arXiv 2210.12649](https://arxiv.org/pdf/2210.12649) |
| InAViT (Roy et al.) | WACV 2024 | Atenção focada nas regiões de interação mão-objeto | Liga HOI e antecipação | [CVF](https://openaccess.thecvf.com/content/WACV2024/papers/Roy_Interaction_Region_Visual_Transformer_for_Egocentric_Action_Anticipation_WACV_2024_paper.pdf) |
| AGA — Action-Guided Attention | ICLR 2026 | Usa as próprias previsões de ação como queries/keys da atenção | Estado da arte recente | [arXiv 2603.01743](https://arxiv.org/html/2603.01743v1) |
| JFAA | EgoVis 2026 (tech report) | Antecipação baseada em JEPA; diz ter ficado em 1.º no desafio EK-100 de 2026 | Mostra a tendência para *world models* tipo JEPA (resultado autorreportado) | [arXiv 2605.20904](https://arxiv.org/pdf/2605.20904) |
| Survey de antecipação de ações | 2023 | Revisão de métodos e benchmarks | Mapa geral da área | [arXiv 2309.17257](https://arxiv.org/pdf/2309.17257) |

## 2. Antecipação de interação com objetos + tempo até ao contacto (Ego4D STA)

| Trabalho | Ano | Ideia principal | Porque nos interessa | Link |
|---|---|---|---|---|
| StillFast | 2022/2024 | Frame parado (onde está o objeto) + vídeo (verbo e tempo até ao contacto) | Prevê **"quando"** (time-to-contact) | [arXiv 2304.03959](https://arxiv.org/html/2304.03959v2) |
| STAformer (ZARRIO) | 2024 | Atenção + affordances para o próximo objeto ativo e o tempo até ao contacto | Mostra que o "quando" é a parte mais difícil | [arXiv 2407.04369](https://arxiv.org/pdf/2407.04369) |
| SOIA-DOD | 2024 | Separa deteção e interação; mais fraco no tempo até ao contacto | Mesma conclusão sobre o "quando" | [arXiv 2407.05713](https://arxiv.org/pdf/2407.05713) |

## 3. Grafos de cena e antecipação de HOI (a ideia do "grafo que antecipa" já existe)

| Trabalho | Ano · venue | Ideia principal | Link |
|---|---|---|---|
| SceneSayer — Towards Scene Graph Anticipation | ECCV 2024 | Prevê relações futuras entre objetos (Action Genome) com Neural ODE/SDE | [arXiv 2403.04899](https://arxiv.org/abs/2403.04899) |
| OOTSM | 2025 | Detetor de grafos congelado + modelo de linguagem para a evolução do grafo | [arXiv 2509.05661](https://arxiv.org/pdf/2509.05661) |
| FORESCENE | 2025 | Prevê nós e arestas do grafo futuro (auto-encoder de grafos + difusão) | link a confirmar |
| HOI-DA | 2026 | Deteção de HOI presente e antecipação futura no mesmo modelo | [arXiv 2604.10397](https://arxiv.org/pdf/2604.10397) |
| HOI4ABOT | 2023/24 | Transformer em tempo real que deteta e antecipa HOI, para robôs | [arXiv 2309.16524](https://arxiv.org/pdf/2309.16524.pdf) |
| GPNN | ECCV 2018 | Grafos espaço-temporais para HOI (CAD-120) | [arXiv 1808.07962](https://arxiv.org/pdf/1808.07962) |

## 4. Física intuitiva (quedas, colisões)

| Trabalho | Ano · venue | Ideia principal | Link |
|---|---|---|---|
| Physion | NeurIPS 2021 D&B | Prever se dois objetos vão tocar-se; os modelos de vídeo ficam muito abaixo dos humanos | [arXiv 2106.08261](https://arxiv.org/pdf/2106.08261) |
| Physion++ | 2023 | Propriedades escondidas (massa, atrito); os modelos falham | [arXiv 2306.15668](https://arxiv.org/pdf/2306.15668) |
| Counterfactual World Modeling | 2023 | Os modelos de previsão de vídeo continuam fracos no Physion | [arXiv 2312.06721](https://arxiv.org/pdf/2312.06721) |
| V-JEPA 2 (Meta) | 2025 | World model de 1,2 mil milhões de parâmetros, treinado em mais de 1 milhão de horas de vídeo | [arXiv 2506.09985](https://arxiv.org/abs/2506.09985) |
| IntPhys 2 | 2025 | Benchmark de física intuitiva; os modelos ainda ficam longe dos humanos | [arXiv 2506.09849](https://arxiv.org/pdf/2506.09849v1) |
| V-JEPA e física intuitiva | 2025 | O V-JEPA "surpreende-se" mais com vídeos fisicamente impossíveis | [arXiv 2502.11831](https://arxiv.org/pdf/2502.11831v1) |
| Kubric (Google) | CVPR 2022 | Gerador de vídeo sintético (PyBullet + Blender) com ground truth | [arXiv 2203.03570](https://arxiv.org/abs/2203.03570) |

## 5. Antecipação de acidentes (o "quando" como métrica principal)

| Trabalho | Ano · venue | Ideia principal | Link |
|---|---|---|---|
| Bao, Yu & Kong — antecipação com incerteza | ACM MM 2020 | Incerteza aleatória vs epistémica; dataset CCD; métrica *time-to-accident* | [arXiv 2008.00334](https://arxiv.org/pdf/2008.00334) |
| Nexar Dashcam Collision Prediction | 2025 | Mostra que marcar o início de um acidente é ambíguo e usa vários anotadores | [arXiv 2503.03848](https://arxiv.org/pdf/2503.03848) |
| Liao et al. — profundidade monocular | 2024 | AP + mTTA em DAD/CCD/A3D/DADA | [arXiv 2409.01256](https://arxiv.org/pdf/2409.01256) |

## 6. Incerteza e conformal prediction

| Trabalho | Ano | Ideia principal | Link |
|---|---|---|---|
| Angelopoulos & Bates — tutorial de conformal prediction | 2021 | Conjuntos de previsão com garantia de cobertura | *(memória)* |
| Gibbs & Candès — Adaptive Conformal Inference | NeurIPS 2021 | Recalibração online quando os dados mudam | *(memória)* |
| Dixit et al. — ACP for motion planning | PMLR 2023 | ACI aplicado a trajetórias de agentes | [NSF PAR](https://par.nsf.gov//servlets/purl/10441190) |
| Zhou, Lindemann & Sesia | 2024 | Bandas conformais para a trajetória completa de peões | [arXiv 2402.09623](https://arxiv.org/pdf/2402.09623) |
| CP-Traj | 2025 | Calibração conformal online em vários passos | [arXiv 2508.13362](https://arxiv.org/html/2508.13362v1) |
| CP para reconhecimento de ações com VLMs | 2025 | Conformal no **reconhecimento**, não na antecipação | [arXiv 2502.06631](https://arxiv.org/html/2502.06631v2) |
| CP + temperature scaling, segmentação/intenção | 2026 | Conformal em segmentação de ações e intenção (teleoperação) | [arXiv 2606.08341](https://arxiv.org/html/2606.08341) |
| Incerteza em antecipação precoce com VLMs (HRI) | 2026 | Avalia a incerteza de VLMs em antecipação precoce | [arXiv 2603.10061](https://arxiv.org/pdf/2603.10061) |
| Incerteza em antecipação de atividades | 2024 | Valores de incerteza, mas sem conformal | [arXiv 2404.18648](https://arxiv.org/html/2404.18648v1) |
| EventHit | ICDE 2023 | Intervalos de frames para eventos futuros em vídeo, calibrados (C-REGRESS) | [PDF](https://www.cs.toronto.edu/~drchao/papers/ICDE2023Ready_EventHit.pdf) |

## 7. Lacunas encontradas (nesta pesquisa; não é prova de que não existe)

- **G1.** Não encontrei nenhum trabalho que aplique conformal prediction à **antecipação** de ações
  em vídeo com garantia de cobertura. Os mais próximos são 2606.08341 (segmentação/intenção) e
  2502.06631 (reconhecimento).
- **G2.** Não encontrei intervalos conformais para o **tempo até ao evento** (próxima ação ou
  contacto) a partir de vídeo. O mais próximo é o EventHit (intervalos de frames).
- **G3.** "Um grafo de cena que antecipa" **já existe** (SceneSayer, OOTSM, FORESCENE, HOI-DA),
  por isso não podemos dizer que isso é novo.
- **G4.** Na previsão física, os modelos de vídeo continuam abaixo dos humanos (Physion, Physion++,
  IntPhys 2).
- **G5.** A calibração online (ACI) já se usa em trajetórias e planeamento de movimento, mas não
  a encontrei em antecipação de ações.

## 8. Hipótese de novidade revista [HYPOTHESIS]

> **Antecipação calibrada de "o quê" e "quando".** Um modelo que prevê a próxima ação como um
> *conjunto conformal* (com cobertura garantida) e o tempo até ela começar como um *intervalo
> conformal*, mantidos calibrados online pelo ciclo de validação (ACI), com ablações à
> representação (vídeo global vs objetos/mãos em grafo).

Limitações desta afirmação: a pesquisa foi curta (12 pesquisas, só resumos). Nas Fases 1 e 2,
procurar especificamente "conformal action anticipation", "conformal early action prediction" e
"conformal time-to-contact" antes de escrever "to our knowledge".
