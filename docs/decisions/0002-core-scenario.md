# ADR 0002 — Cenário principal: antecipar ações humanas no EPIC-KITCHENS-100

- Data: 2026-12-20 · Estado: aceite · Decidido por: utilizador (por recomendação da IA)

## Contexto
A Fase 0 comparou três cenários (ver `docs/phase0/scenario_comparison.md`). O hardware tem uma
GPU de 12 GB, 16 GB de RAM e o SSD externo ligado a USB 2.0.

## Decisão
O núcleo do projeto é a **antecipação de ações humanas no EPIC-KITCHENS-100** (vídeo na primeira
pessoa, numa cozinha), com a contribuição proposta "o quê + quando, calibrados" (lacunas G1, G2, G5).

## Alternativas rejeitadas (por agora)
- B. Física sintética: passa para a Fase 6, como teste de generalidade.
- C. Trajetórias: pouca Computer Vision, e o conformal em trajetórias já existe.

## Consequências
- Usamos as anotações oficiais e as features pré-extraídas do RU-LSTM; não há extração de vídeo
  na fase inicial.
- Licença dos dados CC BY-NC 4.0: o projeto é só para fins não comerciais (portfólio e investigação).
- O "quando" (tempo até à próxima ação) calcula-se a partir dos instantes de início anotados.
