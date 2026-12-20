# Instalação (verificada nesta máquina a 2026-12-20)

- Ubuntu, Python 3.14.4 do sistema, driver NVIDIA 595 (CUDA 13.2), RTX 3060 12 GB.
- Ambiente isolado `.venv` dentro do projeto.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
mkdir -p .cache/tmp
TMPDIR=$PWD/.cache/tmp .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install lmdb tqdm matplotlib
```

Porque o `TMPDIR`: nesta máquina o `/tmp` é um tmpfs com pouco espaço livre (1,6 GB). O wheel do
PyTorch (820 MB, mais os pacotes CUDA) não cabia e a primeira instalação falhou com
"Disk quota exceeded".

Versões instaladas: torch 2.11.0+cu128, numpy 2.5.5, pandas 3.1.2, pytest 9.2.0, lmdb 3.0.0,
matplotlib 3.11.2.

## Onde ficam os dados (ADR 0001)
- `data/raw/epic100_annotations`, `data/raw/rulstm_ek100`: CSVs (~13 MB)
- `data/raw/rulstm_features/{obj,rgb,flow}/data.mdb`: 45 + 89 + 89 GB (NVMe)
- `data/features/`: caches compactas (~5 GB ancoradas + ~6 GB de grelha)
- `data/checkpoints/`, `data/preds/`: modelos e previsões

Os LMDB brutos podem ir para o arquivo no SSD externo (`/run/media/barbosaz1/Backup/digital-sixth-sense/`)
depois de extraídas as caches. Pelo USB 2.0, copiar os 223 GB demora ~1,5 h.

## Demo (ciclo 7)
- Vídeo original: `data/raw/videos/P08_14.MP4` (573 MB, de `data.bris.ac.uk`, sem conta).
- Cópia para o browser: `demo/media/P08_14_540p.mp4` (ffmpeg; comando em `docs/cycles/07-demo.md`).
- Servir: `.venv/bin/python scripts/serve_demo.py`. Atenção: o `python -m http.server` não serve
  para isto, porque não suporta saltos no vídeo.

## Nota sobre o /tmp
O `/tmp` desta máquina é um tmpfs com uma quota por utilizador. Ficou cheio com pastas temporárias
de outros programas (~5,7 GB). Os scripts do projeto usam
`TMPDIR=$PWD/.cache/tmp`.
