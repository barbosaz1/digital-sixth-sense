# Digital Sixth Sense

**Anticipating what a person will do next — and when — from egocentric video, with confidence
that is calibrated and corrects itself online.**

Classic computer vision recognises what is happening. This project studies *anticipation*: given
video up to now, predict the next action, how soon it will start, and a prediction set / interval
that contains the truth with a guaranteed probability. The system then checks its own predictions
against what really happened and re-calibrates on the fly (adaptive conformal inference).

Benchmark: EPIC-KITCHENS-100 action anticipation (100 h of kitchen video, 3806 verb–noun actions).
Hardware: a single RTX 3060 (12 GB), 16 GB RAM.

> Status: research prototype (cycles 1–14 done, 2026-12-22). All numbers below were produced by the code
> in this repository on the author's machine; nothing is copied from papers except where labelled.
> Full tables: [`docs/RESULTS.md`](docs/RESULTS.md).

## What is in here

| Piece | What it does | Code |
|---|---|---|
| Protocol & data | EK-100 annotations → anticipation samples (τ_a = 1 s), video-level tuning split, leakage checks | `src/dss/data/epic100.py` |
| Vision-free baselines | frequency prior and a first-order Markov "grammar of cooking" (+ shuffled-context control) | `src/dss/baselines/frequency.py` |
| Feature cache | 223 GB of RU-LSTM per-frame features → 14-step anchored caches + a 4-fps whole-video grid | `src/dss/data/features.py`, `grid.py` |
| Multi-horizon anticipation | causal temporal transformer; one pass predicts every horizon 0.25–3.5 s; logit adjustment for the long tail | `src/dss/models/anticipation.py` |
| Recognise-then-transition | explicit factorisation p(next \| video) = Σ p(next \| present) · p(present \| video), fused with the direct model | `scripts/fuse_context.py` |
| Calibrated "what" | split conformal (LAC, APS) prediction sets + adaptive conformal inference over the video stream | `src/dss/uncertainty/conformal.py` |
| Calibrated "when" | time-to-next-action as ordinal classification over 0.25 s bins with right-censoring, conformalised quantile intervals (CQR), imminence AUROC | `src/dss/models/when.py`, `scripts/train_when.py` |
| Live demo | plays a held-out video beside what the system predicts every 0.25 s, from the past only: next action, imminence, conformal sets, the online validation loop | `scripts/export_demo.py`, `demo/index.html` |
| Search & ensemble | random hyperparameter search chosen on the tune split only, seed ensembles (mean log-probabilities) | `scripts/hparam_search.py`, `scripts/ensemble_preds.py` |
| Object boxes | open-vocabulary detection (OWLv2) drawn over the demo videos; objects the model expects next are highlighted | `scripts/detect_objects.py` |
| CCTV anomaly & theft | causal TCNs that start from CLIP's zero-shot answer and learn a correction (weak labels, MIL), conformal alarm threshold, opening-hours schedule | `src/dss/surveillance/`, `scripts/ucf_lab.py` |
| CCTV demo | real UCF-Crime test videos with the live score, alarm by hour of day, likely class and object boxes | `scripts/export_cctv_demo.py`, `demo/cctv.html` |
| CCTV app | local web app for anyone: upload a video, use this device's camera, or connect IP / USB / phone cameras; live alarms, event log, schedule (PT/EN) | `src/dss/app/`, `start_app.sh`, [`docs/APP.md`](docs/APP.md) |

## Key findings so far

See [`docs/RESULTS.md`](docs/RESULTS.md) for every number and [`docs/cycles/`](docs/cycles) for
the analysis. EK-100 validation, τ_a = 1 s, mean top-5 recall (%), mean ± std over 3 seeds.

| Model (same frozen RU-LSTM features) | Verb | Noun | Action |
|---|---|---|---|
| Markov chain given the *true* previous action (no pixels) | 17.6 | 30.8 | 14.0 |
| RU-LSTM (published) | 27.8 | 30.8 | 14.0 |
| Causal multi-horizon transformer, rgb + flow + obj | 37.9 ± 2.2 | 37.6 ± 0.5 | 16.5 ± 0.2 |
| + recognise-then-transition fusion | 39.1 ± 1.3 | 37.8 ± 0.2 | 17.0 ± 0.0 |
| **+ 5-seed ensemble (config chosen on the tune split)** | **40.9** | **38.7** | **17.4** |

1. **A large part of anticipation is recognising the present.** A count-based Markov chain that is
   given the true previous action (no pixels) matches RU-LSTM on nouns and actions. Shuffling the
   context drops it to chance, so this is signal, not leakage. Making that factorisation explicit
   and fusing it with the direct model adds a small, seed-stable gain (+0.5 action).
2. **+3 action points over RU-LSTM from the same features**, with a 3.7 M-parameter model that
   trains in ~4 min on an RTX 3060. RGB alone already matches RU-LSTM; flow adds nothing on top.
   This is a fair comparison, not state of the art: end-to-end video backbones are stronger.
3. **The coverage guarantee holds on real data.** Conformal sets reach 0.90 ± 0.01 coverage at a
   90 % target for verbs, nouns and actions. They under-cover rare classes (reported, not hidden).
4. **The online validation loop is needed, in both directions.** Calibrated on training
   participants and run over new participants, static sets *under*-cover nouns (0.865 at a 90 %
   target) and *over*-cover verbs (0.918). Adaptive conformal inference brings both to 0.90 by
   growing or shrinking the sets as the stream goes.
5. **"When" is the hard part.** Calibrated intervals for the time to the next action are only
   ~14 % narrower than a marginal baseline. The video model does rank "an action starts within
   1 s" much better than an elapsed-time oracle (AUROC 0.73 vs 0.61).

6. **Search barely helps; ensembling does.** A 12-configuration search moved a single model by +0.2
   action (within seed noise). Averaging 5 seeds adds +0.4 action, +1.8 verb and +1.0 on unseen
   actions.

### Second scenario: theft and anomalies on security cameras

All models are causal (they see the past only) and trained on UCF-Crime with video-level labels.

| Model | UCF-Crime, 200 held-out videos: AUC | same, theft family | XD-Violence, no training there: AUC / AP |
|---|---|---|---|
| TCN on CLIP features (cycle 10, 3 seeds) | 0.882 | 0.956 | 0.779 / 0.403 |
| **+ zero-shot start + text prompts, 10 networks (cycle 14)** | 0.881 | 0.949 | **0.849 / 0.603** |
| ABD-CLIP (published) | – | – | 0.811 / 0.527 |

- **No gain on familiar footage, a clear one on unfamiliar footage.** On UCF-Crime the two models tie (paired 95 % CI
  of the difference −0.017 to +0.015). On XD-Violence (films, news, internet) the new one is much better.
- **Read the XD-Violence column with care:** it was looked at while choosing the model (the number of epochs came from
  it), so it is optimistic. A claim to beat other methods needs a dataset we have never used.
- On all 290 official UCF-Crime test videos the model gets 0.853, but 90 of them were used for model choices. Offline
  methods that see the whole video do better: VadCLIP reports 0.880 with the same features, recent work up to ~0.92.
- **Predicting the next event is still weak:** 20 % right at 2 s against 15 % by chance, and most of that is
  recognising the present. Warning *before* an anomaly is close to chance (AUC 0.55 within the same video). Neither is
  in the app. Details and failed ideas: [`docs/cycles/14-unseen-video.md`](docs/cycles/14-unseen-video.md).

- The conformal alarm keeps false alarms near the chosen budget (0.02 → 0.032, 0.05 → 0.046, 0.20 →
  0.184 of normal minutes), and the budget follows the store's opening hours.
- **Scene bias, measured on the cycle-10 model:** anomalous videos score high long before the event (AUC 0.93 against normal
  videos), so "alarms before the event" are not reported as early warning. Compared within the same
  video, theft scores do rise about 12 s before the annotated start; other classes do not. Only 21
  videos: a lead, not a conclusion.

<p align="center"><img src="docs/figures/ucf_onset_profile.png" width="560" alt="Anomaly score minus the video median around the annotated start: theft videos rise about 12 seconds before the start, other anomalies only at the start"></p>

<p align="center"><img src="docs/figures/aci_noun.png" width="560" alt="Rolling coverage of noun prediction sets: static calibration drops to 0.73 on hard stretches, adaptive conformal stays near 0.90 by enlarging sets"></p>
<p align="center"><img src="docs/figures/horizon_curve.png" width="560" alt="Action mean top-5 recall versus anticipation time for each modality combination"></p>

## Live demo

A local page plays a validation video that the models never saw (EPIC-KITCHENS-100, P08_14) next to
what the system thinks at that instant, using only the last 3.5 s:
- the top-5 next actions
- the chance that an action starts within 1 s, and an 80 % interval for when
- 90 % prediction sets for the verb and the noun
- the adaptive-conformal loop, which checks each prediction only when the predicted action really
  starts

A timeline shows the imminence curve against the real action starts and the official top-5 hits
and misses. OWLv2 boxes label the objects in view, and objects the model expects to be used next turn
yellow. Keyboard: `space`, `h`/`l`, `j`/`k`, `t`, `o`, `z`.

A second page (`cctv.html`) plays real UCF-Crime test videos (44 theft/robbery, 6 normal) with the
live anomaly score, the alarm for the chosen hour of the day, the likely class and object boxes.
Keyboard: `a` next alarm, `,`/`.` hour, `n`/`p` video. See `docs/cycles/11-cctv-demo.md`.

```bash
.venv/bin/python scripts/export_demo.py --video P08_14   # needs the cached features + the video (see docs/cycles/07-demo.md)
.venv/bin/python scripts/serve_demo.py                   # http://127.0.0.1:8765
```

## CCTV app

A local app turns the CCTV model into something anyone can use, in a dark control-room interface:
- upload a video file
- use this device's camera
- connect IP cameras (RTSP/HTTP/HLS, with a helper for common brands), USB or phone cameras

It shows:
- the live anomaly score and the alarm for the current period of the day
- the likely type and the trend
- an event log with snapshots

Everything stays on the machine (127.0.0.1 by default; `--lan` adds an access token).

**The trained weights are not in this repository.** To run the app you must first download VadCLIP's UCF-Crime
features and train the 10 networks (`docs/cycles/14-unseen-video.md`).

```bash
.venv/bin/python scripts/build_app_model.py   # once: the 10 trained networks + their conformal calibration
./start_app.sh                                # http://127.0.0.1:8770
```

**Before trusting it, we checked that the app rebuilds the model's input from raw video.** On 50 test
videos:
- **features:** mean cosine 0.989 with VadCLIP's released features
- **scores:** median correlation 0.969
- **alarms:** the same as with the released features, within noise (36 of 44 theft videos at the closed-store setting)

Getting there exposed two traps: the official test list uses the *mirrored* crop, and ffmpeg's `fps`
filter sometimes picks the neighbouring frame.

One live step takes 37 ms on the RTX 3060 (~14 cameras in real time). On 4 CPU threads the smaller cycle-12 model
took 521 ms, so expect one camera at most.
Guide: [`docs/APP.md`](docs/APP.md). Details: [`docs/cycles/12-cctv-app.md`](docs/cycles/12-cctv-app.md).

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[train,dev]"   # torch with CUDA: see docs/SETUP.md
.venv/bin/python -m pytest                                          # unit tests
.venv/bin/python scripts/run_label_baselines.py                     # cycle 1 (needs only the annotations)
./scripts/download_features.sh                                      # 223 GB, resumable
.venv/bin/python scripts/extract_features.py --modality rgb --modality flow --modality obj
.venv/bin/python scripts/extract_grid.py --modality rgb --modality flow --modality obj
.venv/bin/python scripts/train_anticipation.py --modalities rgb flow obj --tag rgb_flow_obj   # or: bash scripts/overnight.sh
.venv/bin/python scripts/fuse_context.py --tag rgb_flow_obj
.venv/bin/python scripts/conformal_what.py --tag rgb_flow_obj
.venv/bin/python scripts/train_when.py --modalities rgb flow obj --tag rgb_flow_obj
.venv/bin/python scripts/summarize_results.py && .venv/bin/python scripts/make_figures.py
```

## How this project is run

It follows a build–teach–verify protocol (`docs/PROMPT.md`): every development cycle has a lesson
(`docs/lessons/`), the implementation, a technical walkthrough and verified results
(`docs/cycles/`). Decisions are recorded as ADRs (`docs/decisions/`). Authorship is tracked
honestly in `docs/AUTHORSHIP.md`: the implementation was written by an AI pair-engineer
(Claude); research decisions and the final assessment belong to the author.

## Data and licences

The code is under the [MIT licence](LICENSE). That does not cover the datasets, features or pretrained models, which
keep their own terms and are **not redistributed here**. Weights trained on them inherit those limits: treat them as
research-only.

EPIC-KITCHENS-100 annotations and RU-LSTM features are © their authors, CC BY-NC 4.0
(non-commercial). Cite: Damen et al., *Rescaling Egocentric Vision*, IJCV 2022; Furnari &
Farinella, *Rolling-Unrolling LSTMs for Action Anticipation from First-Person Video*, TPAMI 2020.

| Used for the cameras | Terms | Cite |
|---|---|---|
| UCF-Crime videos | no licence found on the official page: treated as research-only | Sultani, Chen & Shah, *Real-world Anomaly Detection in Surveillance Videos*, CVPR 2018 |
| XD-Violence (test features) | not confirmed: treated as research-only | Wu et al., *Not only Look, but also Listen*, ECCV 2020 |
| VadCLIP CLIP features | code Apache-2.0; features extracted from the two datasets above | Wu et al., *VadCLIP*, AAAI 2024 |
| UCA captions | Apache-2.0, "exclusively for academic and research purposes" | Yuan et al., *Towards Surveillance Video-and-Language Understanding*, CVPR 2024 |
| CLIP ViT-B/16 | MIT (code) | Radford et al., ICML 2021 |

## Responsible use

This is a research prototype, not a security product. It misses events and raises false alarms, and it reacts to the
kind of place as well as to what happens there. Do not use it to accuse or act against a person without a human
checking the video. It does not identify people or faces. Follow local data-protection and CCTV law.
