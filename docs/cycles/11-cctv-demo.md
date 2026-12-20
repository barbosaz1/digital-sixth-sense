# Ciclo 11 — Demo de câmaras de segurança com vídeos reais (issue #4)

Lição: `docs/lessons/11-from-model-to-operator.md`. Código escrito pela IA. Decisões do utilizador:
descarregar os vídeos de teste do UCF-Crime (7,84 GB) e usar só os de furto/assalto e alguns normais.

## Como correr
```bash
# vídeos de teste (cópia no Hugging Face: backseollgi/UCF-Crime_TEST_SET, 7,84 GB, tar.gz)
#   -> data/raw/ucf_crime/videos_download/UCF-Crime_TEST_SET.tar.gz
#   só os 44 de furto/assalto + 6 normais (seed 0) são extraídos para data/raw/ucf_crime/test_videos/
.venv/bin/python scripts/export_cctv_demo.py --video-dir data/raw/ucf_crime/test_videos     # ~3 min
for f in data/raw/ucf_crime/test_videos/*/*.mp4; do n=$(basename $f .mp4)
  .venv/bin/python scripts/detect_objects.py --video $n --source $f --vocab configs/cctv_vocab.txt \
    --out demo/media/cctv/${n}_objects.json --fps 3 --threshold 0.25 --max-boxes 10 --batch 8; done   # ~50 min
.venv/bin/python scripts/serve_demo.py        # http://127.0.0.1:8765/cctv.html
```

## B. O que foi implementado
- `scripts/export_cctv_demo.py`:
  - junta as 3 seeds do ciclo 10 (média das probabilidades)
  - **recalibra os limiares para o ensemble**, um por período do horário
  - grava um JSON por vídeo (score, classes, anotação em segundos) e converte o vídeo para H.264
- `scripts/detect_objects.py`: ganhou `--vocab`, `--out` e `--width`. A lista da demo está em
  `configs/cctv_vocab.txt` (pessoa, mala, mochila, caixa registadora, prateleira, carro, …).
- `demo/cctv.html`, com o mesmo desenho da demo da cozinha:
  - vídeo com moldura vermelha e "ALARM" quando o score passa o limiar
  - caixas de objetos (pessoas a azul, o resto em azul mais claro)
  - cartões:
    - **Anomaly now:** score e limiar
    - **Store clock:** a hora muda o limiar
    - **What kind:** classes dos últimos 5 s, esbatidas quando não há alarme
  - linha temporal com score, limiar, alarmes e anotação
  - teclas: `a` próximo alarme, `,` / `.` hora, `n` / `p` vídeo
- `demo/index.html`: navegação "Kitchen | CCTV" e a correção do `[hidden]` (a regra `display` do CSS
  mostrava elementos escondidos).

## C. Decisões
- **Tempo causal honesto:** o snippet i (frames 16i a 16i+15) só tem score quando acaba, em
  t = 16(i+1)/fps. A página mostra sempre o último snippet completo.
- **A hora é simulada** (o UCF-Crime não tem relógio). Um controlo de 0 a 23 h escolhe o período e o
  limiar. Na prática, viria do relógio da câmara.
- **Sem som** nos vídeos convertidos (`-an`): não é usado e reduz o que fica guardado.
- **Normais escolhidos ao acaso** (seed 0), não escolhidos a dedo para a demo ficar bonita.
- **Sem armas no vocabulário.** A primeira versão tinha "knife" e "handgun", a vermelho. Vi três casos
  a olho (Burglary037, Stealing058, Shoplifting005): os três eram falsos (um objeto escuro nas mãos,
  uma mão na porta de um carro, telemóveis num expositor). Num sistema de segurança, desenhar uma "arma"
  sobre uma pessoa inocente é pior do que não desenhar nada. Tirei as duas classes e corri a deteção
  de novo. As caixas antigas ficaram em `.cache/bak/cctv_objects_v1/`.

## D. Números destes 50 vídeos (ensemble das 3 seeds)
Limiares: aberto 0,544 (α 0,02) · a fechar 0,371 (α 0,05) · fechado 0,094 (α 0,20).

| Período | furtos com alarme durante o evento | furtos sem nenhum alarme | tempo em alarme (furtos) | tempo em alarme (normais) |
|---|---|---|---|---|
| aberto | 0,73 (32/44) | 8 | 0,51 | 0,000 |
| a fechar | 0,80 (35/44) | 7 | 0,63 | 0,000 |
| fechado | 0,86 (38/44) | 5 | 0,81 | 0,049 |

## E. O que se vê na demo (e que os números já diziam)
- **Viés de cena à vista:** em muitos vídeos de furto, o alarme está ligado quase o vídeo todo
  (Burglary032, Stealing062: 100%), antes de o evento começar. O modelo reage ao tipo de cena. Num
  sistema real isto seria um problema: o operador deixaria de confiar no alarme.
- **Furtos discretos falham:** 5 vídeos de Shoplifting (010, 022, 027, 033, 039) nunca dão alarme,
  nem com o limiar mais baixo. São furtos rápidos e pequenos, com pouca diferença visual.
- **Normais:** 5 dos 6 nunca dão alarme; um (Normal_Videos_019) dá alarme 29% do tempo só com o
  limiar de loja fechada.
- **Pessoas com score baixo:** no vídeo de 320×240, o OWLv2 dá às pessoas scores perto do limiar
  (mediana ~0,28). Baixar o limiar traria mais caixas erradas.

## F. Limites
- 50 vídeos, escolhidos por classe: os números da secção D não substituem os do ciclo 10.
- Os vídeos vêm de uma cópia de terceiros no Hugging Face de um dataset para investigação. Ficam só no
  disco local (`demo/media/` e `data/` estão fora do git).
