# Fase 0 — Comparação dos cenários principais

Contexto: RTX 3060 12 GB · Ryzen 7 2700X (8 núcleos / 16 threads) · **16 GB de RAM** (já havia
~12 GB em uso no momento da verificação) · NVMe com ~575 GB livres · SSD externo de 2 TB a
USB 2.0 · 5 a 10 h por semana · sem prazo · experiência atual: scikit-learn.

Escala: ●●● bom · ●● médio · ● fraco (para nós, com este hardware).

| Critério | A. Antecipar ações humanas (EPIC-KITCHENS-100) | B. Quedas e física (sintético, PyBullet) | C. Trajetórias e colisões de pessoas (ETH/UCY, SDD) |
|---|---|---|---|
| Dados disponíveis | ●●● features pré-extraídas do RU-LSTM: não é preciso descarregar o vídeo bruto | ●●● geramos nós; ground truth exato (incluindo o instante do contacto) | ●●● datasets pequenos e públicos |
| Cabe no hardware | ●●● cabeças leves em cima de features | ●●● simulação em CPU, renderização simples | ●●● muito leve |
| Força do benchmark | ●●● benchmark de referência com leaderboard | ●● Physion existe, mas os nossos dados são próprios | ●●● benchmark clássico |
| Espaço para novidade | ●●● G1, G2 e G5 (conformal em antecipação, "quando" calibrado) | ●● física intuitiva é uma área quente, mas muito trabalhada | ● conformal em trajetórias já existe (Dixit 2023, Zhou 2024, CP-Traj 2025) |
| Quanto é Computer Vision | ●● as features já vêm extraídas (aprende-se modelação temporal) | ●●● deteção, tracking, render, tudo de raiz | ● os modelos usam coordenadas, não imagens |
| Demo ao vivo | ●● vídeo de cozinha na primeira pessoa; a câmara do PC dá outro ponto de vista | ● o salto do simulador para o real é difícil (um copo de verdade) | ●●● câmara a olhar para pessoas a andar |
| Licenças / acesso | ●● EPIC-KITCHENS é CC BY-NC (não comercial); sem conta | ●●● sem licenças | ●●● sem licenças |
| Risco | ●● top-5 recall baixo em todos os métodos (é um problema difícil) | ●● passagem para dados reais | ●●● baixo risco, mas pouco valor novo |

## Recomendação da IA

**A — Antecipar ações humanas no EPIC-KITCHENS-100**, com a contribuição "o quê + quando,
calibrados":
1. Dados reais, benchmark respeitado, comparação direta com RU-LSTM, AVT e trabalhos recentes.
2. Cabe nos 12 GB: as features já existem, por isso o tempo vai para os modelos e para a
   investigação, não para extrair vídeo durante dias com um SSD a USB 2.0.
3. As lacunas G1, G2 e G5 são as mais claras desta pesquisa.
4. **B (física)** fica como Fase 6: a mesma formulação, aplicada a dados sintéticos, mostra que a
   contribuição é geral e não só um truque para um dataset.

Quando o modelo existir, o tempo até à próxima ação vem diretamente das anotações (cada ação
tem o instante em que começa). Por isso dá para treinar e avaliar o "quando" sem anotar nada à mão.

**A decisão é do utilizador** (fica registada em `docs/decisions/0002-core-scenario.md` depois de escolher).
