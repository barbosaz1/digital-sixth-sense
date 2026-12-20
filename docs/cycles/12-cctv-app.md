# Ciclo 12 — Aplicação de videovigilância com interface gráfica (issue #10)

Lição: `docs/lessons/12-from-demo-to-app.md`. Código escrito pela IA. Pedido e decisões do utilizador:
- uma interface para qualquer pessoa usar, com upload de vídeos, a câmara do dispositivo e câmaras
  de qualquer tipo
- o estilo de três referências do Pinterest (painéis escuros, linhas finas, um acento vermelho)
- aplicação web local, em português e inglês
- download do CLIP ViT-B/16 (~600 MB)

Guia de utilização: `docs/APP.md`.

## Como correr
```bash
.venv/bin/python scripts/build_app_model.py        # uma vez: junta os 3 modelos e a calibração (13,5 MB)
./start_app.sh                                     # abre http://127.0.0.1:8770
.venv/bin/python scripts/validate_app_features.py  # validação da secção D (~3 min, precisa dos vídeos de teste)
```

## B. O que foi implementado
- `src/dss/app/engine.py`:
  - CLIP ViT-B/16 + os 3 TCNs do ciclo 10 (média), com a mesma suavização da demo
  - `Stream` para fontes ao vivo
- `src/dss/app/video.py`:
  - leitura com ffmpeg: uma frame em cada 16/30 s, escolhida por contagem
  - conversão para H.264
  - `redact` esconde as palavras-passe
- `src/dss/app/live.py`:
  - câmaras com ffmpeg: RTSP, HTTP/MJPEG, HLS, RTMP, SRT, UDP, `/dev/videoN` e ficheiros em ciclo
  - a câmara do browser
  - eventos de alarme com imagem do pico
- `src/dss/app/jobs.py`: vídeos enviados, analisados em segundo plano.
- `src/dss/app/store.py`: definições, câmaras (ficheiro em modo 600) e eventos, em `data/app/`.
- `src/dss/app/server.py`:
  - servidor só com a biblioteca padrão do Python
  - API JSON, MJPEG e vídeo com saltos (Range)
  - proteções da lição 12
- `src/dss/app/web/`: interface sem build nem bibliotecas externas (funciona sem internet), com 7
  páginas:
  - visão geral
  - ao vivo, com vista de uma câmara
  - analisar vídeo
  - câmaras, com assistente por marca (Hikvision, Dahua, Reolink, Tapo, Axis, Uniview, EZVIZ, ONVIF), telemóvel, USB, endereço completo e vídeos de demonstração
  - eventos
  - definições
  - como funciona
- `start_app.sh`, `start_app.bat`, `scripts/install_app_launcher.sh` (entrada no menu de apps).
- `tests/test_app.py`: 8 testes (9 casos).
  - frames escolhidas a 30 e 25 fps
  - ao vivo = vídeo inteiro
  - protocolos recusados
  - palavras-passe escondidas
  - horário validado
  - permissões do ficheiro de câmaras

## C. Decisões
- **Uma frame em cada 0,533 s, por tempo**, qualquer que seja o fps da fonte. A 30 fps é exatamente
  a frame 16·i do VadCLIP.
- **Corte central sem espelho** (`__0`). É a forma normal de usar o modelo numa imagem nova.
- **O score de um passo existe a partir da sua frame** (t = 16·i/fps). A demo do ciclo 11 esperava
  pelo fim das 16 frames, o que era conservador em 0,5 s. Agora sabemos que a feature só usa a
  primeira frame.
- **Alarme com 3 s de tolerância:** um evento só fecha depois de 3 s sem alarme (configurável). Sem
  isto, um furto dava dezenas de eventos curtos.
- **"Previsão" com cuidado:**
  - a página mostra risco, tendência (declive dos últimos 10 s) e tipo provável
  - não faz extrapolação do tipo "passa o limiar em X s", que pareceria uma previsão que o modelo não faz
- **O tipo não aparece no aviso de alarme:** no primeiro passo de um alarme, a classe ainda é ruído
  (por exemplo, "Explosão" num furto).
- **Grelha de câmaras com imagens soltas, vista individual com MJPEG.** O browser só abre ~6
  ligações por servidor; 6 MJPEGs abertos bloqueariam a página.

## D. Validação: a aplicação dá os mesmos números? (50 vídeos de teste, `results/cycle12_app_features.json`)
| Medida | Features originais `__0` | Aplicação (vídeo bruto) | Originais espelhadas `__5` (ciclos 10–11) |
|---|---|---|---|
| semelhança (cosseno) com `__0` | 1 | **0,989** (mín. 0,976) | — |
| correlação dos scores com `__0` (mediana) | 1 | **0,969** | 0,955 |
| AUC por passo, estes 50 vídeos | 0,706 | 0,713 | 0,729 |
| furtos com alarme no evento: aberto / a fechar / fechado | 31 / 34 / 37 de 44 | 33 / 34 / 37 | 32 / 35 / 38 |
| tempo em alarme nos normais, fechado | 0,037 | 0,044 | 0,049 |

**Leitura:**
- A aplicação está mais perto das features originais do que a imagem espelhada que o ciclo 10 usou
  no teste.
- Os alarmes ficam iguais dentro do ruído de 50 vídeos.
- 46 vídeos têm mais um passo na aplicação: o VadCLIP deita fora o último bloco incompleto de 16 frames, e a aplicação não.

**Caminho até aqui (honesto):**
- A primeira versão comparava com o corte espelhado e usava o filtro `fps` do ffmpeg. Dava cosseno
  0,962 (mínimo 0,882) e correlação 0,869.
- O diagnóstico está na lição 12.

## E. Desempenho (medido nesta máquina)
- Um passo ao vivo (CLIP + 3 TCNs): **31 ms na RTX 3060** (dá para ~17 câmaras a tempo real) e
  **521 ms em CPU com 4 threads** (~1 câmara).
- Um vídeo de 95 s foi analisado em 4 s (GPU).

## F. O que foi verificado no browser
- 4 câmaras de demonstração (vídeos em ciclo): grelha, vista individual, alarmes e eventos.
- Um furto analisado: linha temporal, hora simulada, alarmes e tipo provável.
- Definições: horário, sensibilidade e limiar ao vivo.
- Vista de telemóvel (375 px) e PT/EN.

## G. Limites
- **Não testado com uma câmara IP real nem com uma webcam real** (o browser de teste não tem câmara).
  - Testado: o caminho de erro de RTSP (a palavra-passe aparece como `***`), o endpoint da webcam
    com imagens JPEG e as fontes por ficheiro.
- Windows: `start_app.bat` existe mas não foi testado.
- Webcams de outros dispositivos na rede precisam de HTTPS (regra dos browsers). Na rede local, use
  câmaras IP ou upload.
- O modelo continua com o viés de cena do ciclo 10. Com o horário "fechado", 3 das 4 câmaras de
  demonstração ficam quase sempre em alarme.
- Os pesos do modelo e o CLIP não estão no git (licenças e tamanho). Quem clonar o repositório
  precisa das features do UCF-Crime para treinar e de internet para o primeiro download do CLIP.
