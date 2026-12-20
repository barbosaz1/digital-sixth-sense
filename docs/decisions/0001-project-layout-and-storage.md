# ADR 0001 — Organização do projeto e armazenamento

- Data: 2026-12-19 · Estado: aceite · Decidido por: IA (decisão de engenharia de rotina)

## Contexto
O NVMe interno tem ~575 GB livres. O SSD externo de 2 TB (exFAT, "Backup") está ligado a USB 2.0
(~40 MB/s), e não há outro cabo. Há 16 GB de RAM.

## Decisão
- O código fica em `~/Developer/Personal/digital-sixth-sense` (disco interno), com controlo de versões.
- Os dados "quentes" (o que está a ser usado agora) ficam no NVMe, em `data/` (fora do git), até ~300 GB.
- O arquivo "frio" fica em `/run/media/barbosaz1/Backup/digital-sixth-sense/`.
- Há um único ponto de configuração (`DATA_ROOT` / `ARCHIVE_ROOT`), sem caminhos fixos no código.
- Os ambientes Python ficam no disco interno: o exFAT não tem symlinks nem permissões Unix.

## Consequências
O treino nunca lê do SSD lento. Copiar coisas grandes para o arquivo demora, e a IA estima esse
tempo antes de copiar.
