# Sixth Sense CCTV: guia da aplicação

Uma aplicação local que vê vídeo de câmaras de segurança e avisa quando algo parece anormal
(furto, roubo, arrombamento, luta…). Corre toda neste computador: nenhum vídeo ou palavra-passe
sai daqui.

## Abrir
```bash
./start_app.sh                  # abre o browser em http://127.0.0.1:8770
./start_app.sh --lan            # também outros dispositivos na mesma rede (mostra um link com código)
```
No Windows: `start_app.bat` (ainda não testado). Para ter um ícone no menu de apps (Linux):
```bash
scripts/install_app_launcher.sh
```

## As três formas de dar vídeo
| Forma | Onde | Como |
|---|---|---|
| **Ficheiro** | Analisar vídeo | Arrastar um MP4, MOV, MKV, AVI, WebM… (até 8 GB). Analisado em segundos (GPU) e depois visto com o score ao lado. |
| **Câmara deste dispositivo** | Ao vivo → "Usar a câmara deste dispositivo" | Webcam ou câmara do portátil, pelo browser. Se houver várias, escolhe-se na lista. |
| **Câmara IP / outra** | Câmaras → Adicionar câmara | Ver a tabela abaixo. A aplicação liga-se, testa e fica a vigiar em segundo plano. |

### Ligar uma câmara
| Tipo | O que pôr |
|---|---|
| Câmara IP (Hikvision, Dahua/Amcrest/Imou, Reolink, TP-Link Tapo/Vigi, Axis, Uniview, EZVIZ, ONVIF/RTSP genérica) | Escolher a marca e escrever o IP, o utilizador e a palavra-passe. O endereço RTSP é montado sozinho. "Testar" mostra a resolução e o codec. |
| Telemóvel | Android: uma app como «IP Webcam» e o endereço que ela mostra, por exemplo `http://192.168.1.20:8080/video`. |
| USB | `/dev/video0`, `/dev/video1`… (Linux). |
| Endereço completo | Tudo o que o ffmpeg abre: `rtsp://`, `rtsps://`, `http(s)://` (MJPEG ou HLS `.m3u8`), `rtmp://`, `srt://`, `udp://`. |
| Vídeo de demonstração | Vídeos de teste do UCF-Crime tocados em ciclo, para experimentar sem câmara. |

Se o teste falhar:
- confirme o IP e a porta (normalmente 554)
- confirme que o RTSP está ligado nas definições da câmara
- confirme o utilizador e a palavra-passe

## O que se vê
- **Visão geral:**
  - câmaras ativas, alarmes de hoje, período atual e risco mais alto
  - atividade por câmara
  - tipos de evento
  - alarmes por hora e dia da semana
- **Ao vivo:** todas as câmaras numa grelha. A moldura fica vermelha e aparece "ALARME" quando o
  score passa o limiar. Clicar numa câmara abre a vista grande:
  - risco (0 a 1) com o limiar marcado
  - tipo provável nos últimos 5 s
  - tendência
  - linha temporal dos últimos 2 minutos
- **Eventos:** cada alarme fica registado com a imagem do pico, o tipo provável, a duração e o
  período. Exporta para CSV.
- **Definições:**
  - os períodos do dia (por exemplo aberto, a fechar, fechado), cada um com a sua sensibilidade
  - forçar um período
  - guardar imagens ou não
  - som e notificações
  - idioma

## A sensibilidade
Cada período tem um α: a fração de minutos *normais* em que se aceita um alarme falso.
- α = 0,02 dá ≈ 1,2 min/h em cenas normais (pouco sensível, bom com a loja aberta).
- α = 0,20 dá ≈ 12 min/h (muito sensível, bom com a loja fechada).

A aplicação converte o α num limiar com a calibração conformal. A página mostra o limiar ao mexer no
controlo.

## Atalhos
| Tecla | Ação |
|---|---|
| `1`–`7` | mudar de página |
| `Esc` | voltar |
| `?` | ajuda |
| `Espaço` | reproduzir / pausa (vídeo analisado) |
| `h` / `l` | recuar / avançar 5 s |
| `a` | próximo alarme |
| `,` / `.` | hora simulada −1 / +1 |

## Onde ficam as coisas
Tudo fica em `data/app/`, fora do git:
- `settings.json`
- `cameras.json` (modo 600: só o seu utilizador lê)
- `events.jsonl` e `events/*.jpg`
- `uploads/<id>/`: cópia do vídeo enviado e resultado

O botão "Remover" de uma análise apaga só a cópia da aplicação, nunca o ficheiro original.

## Segurança
- **Endereço:** por omissão só responde em 127.0.0.1 e recusa outros nomes de servidor (proteção
  contra DNS rebinding).
- **Pedidos de outros sites:** os pedidos que mudam alguma coisa exigem um cabeçalho que outros
  sites não conseguem enviar (proteção contra CSRF).
- **Modo `--lan`:**
  - pede um código aleatório (no link mostrado ao arrancar)
  - não aceita ficheiros locais como câmara
  - não tem HTTPS: use-o só numa rede de confiança
- **Palavras-passe:** nunca são mostradas (`***`) nem escritas nos registos.
- **O modelo:** não identifica pessoas nem rostos.
- **A lei:** use câmaras só onde tem autorização e cumpra a lei de proteção de dados e de
  videovigilância.

## Limites
- **Deteta, não adivinha.** O score mede o que está a acontecer agora. Às vezes sobe antes do
  evento, mas isso não é garantido.
- **Viés de cena:** reage também ao tipo de sítio (por exemplo, uma loja vazia à noite).
- **Treino:** foi treinado com CCTV de baixa resolução (UCF-Crime). Noutros sítios, verifique antes de
  confiar.
- **Velocidade:** com GPU (RTX 3060) dá para ~17 câmaras a tempo real. Só com CPU (4 threads), ~1
  câmara.

Como funciona por dentro e a validação: `docs/cycles/12-cctv-app.md`.
