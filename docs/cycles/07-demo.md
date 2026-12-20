# Ciclo 7 — A demo visual (passos B, C, D)

Lição: `docs/lessons/07-demo.md`. Código escrito pela IA. Decisões do utilizador: fazer a demo,
descarregar um vídeo (P08_14, 573 MB) e usar o layout com painel lateral.

## Como correr
```bash
.venv/bin/python scripts/export_demo.py --video P08_14     # ~1 min, precisa da GPU
.venv/bin/python scripts/serve_demo.py                     # http://127.0.0.1:8765
```
O vídeo para o browser (`demo/media/P08_14_540p.mp4`) é uma cópia a 960×540 e 30 fps do original
(`data/raw/videos/P08_14.MP4`), feita com ffmpeg (comando em "Decisões"). `demo/media/` não entra
no git: são dados derivados do EPIC-KITCHENS (CC BY-NC).

## B. O que foi implementado
- `scripts/train_when.py`: agora também guarda o modelo
  (`data/checkpoints/when_{tag}_seed{s}.pt`). Voltei a treiná-lo e os resultados ficaram
  **iguais** aos da noite (o treino é determinístico com a seed 0).
- `scripts/export_demo.py`: corre o modelo "o quê + quando" a cada 0,25 s do vídeo e escreve
  `demo/media/{video}.json` (300 KB).
- `scripts/serve_demo.py`: um servidor local com pedidos *Range*.
- `demo/index.html`: a página. Uma só, sem dependências externas.
- `src/dss/uncertainty/conformal.py`: correção de um bug latente (ver "Bugs").

## C. Como o código funciona
1. **Calibração** nos vídeos de afinação (participantes do treino, nunca usados para treinar):
   - tempo: CQR a 80%; o q̂ deu −0,18 s, o que quer dizer que os intervalos brutos do modelo já
     eram largos demais e o conformal estreita-os
   - verbo e nome: LAC a 90%, com as probabilidades das ações somadas por verbo e por nome
2. **No vídeo**, em cada passo k ≥ 14 (t ≥ 3,5 s), o modelo vê as linhas k−13..k da grelha.
   Guarda o top-5 de ações, P(início ≤ 1 s), o intervalo e os conjuntos.
3. **ACI com atraso.** Cada previsão entra numa fila e só é verificada quando a ação seguinte
   começa (t + Δ). As previsões censuradas (> 8 s) nunca são verificadas.
4. **Uma atualização do α por ação confirmada.** A 4 Hz, as ~20 previsões sobre a mesma ação são
   confirmadas todas de uma vez e estão fortemente correlacionadas. A primeira versão dava um passo
   por previsão (γ = 0,02): o α chegou a −0,33 e os conjuntos ficaram com **todos** os 97 verbos.
   A versão final dá **um** passo por ação confirmada, com o erro médio (γ = 0,05). O α fica entre
   0,05 e 0,15 e os conjuntos têm ~14 verbos e ~51 nomes.
5. **Marcas do protocolo:** as previsões fundidas do ciclo 4 (o modelo oficial, 1 s antes de cada
   ação), com a indicação de acerto ou falha.
6. **Página:**
   - `requestAnimationFrame` lê `video.currentTime`; o passo é ⌊t / 0,25⌋ − 14, sempre do
     passado
   - o painel só é redesenhado quando o passo muda
   - a linha do tempo é um canvas redesenhado a cada frame: uma janela de 30 s que segue o vídeo,
     ou o vídeo inteiro (tecla `z`); o futuro aparece escurecido
   - atalhos: espaço, `h`/`l` (±0,25 s), `j`/`k` (ação anterior/seguinte, 1,5 s antes do início),
     `[`/`]` (velocidade), `t` (mostrar a verdade), `z` (vista)

### Decisões
- **O modelo "o quê + quando" a qualquer instante**, e não o de antecipação: este só foi treinado
  1 s antes de cada ação (lição 07, secção 2).
- **Vídeo P08_14:** o modelo oficial acerta 39,5% aqui, contra 36,4% em toda a validação. É
  representativo, nem escolhido a dedo para parecer bom. Também é o mais pequeno dos candidatos.
- **Cópia a 540p:** `ffmpeg -vf scale=960:-2,fps=30 -c:v libx264 -crf 25 -g 30 -movflags +faststart`.
  São 31 MB em vez de 573, e o keyframe a cada 1 s torna os saltos instantâneos.
- **Servidor próprio:** o `http.server` do Python ignora os pedidos *Range*, e sem eles o browser
  não consegue saltar no vídeo (descobri ao testar: o vídeo voltava sempre a 0:00).

### Bugs encontrados e corrigidos
- `conformal_quantile` com α ≥ 1 (posto ≤ 0) devolvia a **maior** pontuação (o conjunto
  máximo), em vez de um conjunto vazio. O `adaptive_conformal` já tratava este caso à parte, por
  isso **os resultados do ciclo 5 não mudam**. Novo teste: `test_quantile_extreme_alphas`.
- O ACI por previsão a 4 Hz era instável (ponto 4 acima).

## D. Verificação
- `pytest`: 31 testes verdes.
- A exportação foi corrida duas vezes, antes e depois da correção do quantil: o JSON ficou igual
  byte a byte.
- Uma verificação à parte confirmou que as marcas "confirmado/falhado" do ACI correspondem aos
  conjuntos guardados em todos os 487 passos verificados.
- No browser embutido: sem erros na consola; o salto no vídeo, os atalhos e as duas vistas da linha
  do tempo funcionam.
- **Números neste vídeo** (uma amostra pequena, por isso com ruído):

  | Métrica | P08_14 | Validação inteira |
  |---|---|---|
  | protocolo oficial, top-5 de ações | 39,5% (43 ações) | 36,4% |
  | AUROC de iminência a 1 s | 0,729 | 0,728 |
  | cobertura dos intervalos "quando" (alvo 80%) | 0,79 | 0,80 |
  | cobertura dos conjuntos verbo · nome (alvo 90%) | 0,87 · 0,92 | — |
  | tamanho médio dos conjuntos verbo · nome | 14 · 51 | — |

  A cobertura dos verbos com ACI é igual à estática neste vídeo (422/487). É uma coincidência,
  verificada: os conjuntos diferem em tamanho, mas o número de acertos é o mesmo.

## Leitura honesta
- A previsão "a qualquer instante" é útil quando a próxima ação é previsível pelo que as mãos
  estão a fazer (encher a chaleira → fechar a torneira). Falha nas mudanças de plano
  (abrir o frigorífico → escolher folhas de hortelã).
- Os conjuntos de nomes (~51 de 300) ainda são grandes para um produto. O verbo é mais utilizável.
- O ACI num só vídeo de 2,5 min tem poucas confirmações (~40 ações). A sua vantagem vê-se melhor
  na validação inteira (ciclo 5).
