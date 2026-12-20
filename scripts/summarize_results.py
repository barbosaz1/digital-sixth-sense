"""Generate docs/RESULTS.md from the JSON files in results/ (no hand-copied numbers)."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from dss import paths


def _search_best() -> str | None:
    f = paths.RESULTS / "cycle8_hparam_search.json"
    return json.loads(f.read_text())["best"]["tag"] if f.exists() else None


def load(pattern):
    """Result files, without the hyperparameter-search runs (hp*) except the one the search chose."""
    best = _search_best()
    out = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(paths.RESULTS / pattern)))]
    return [d for d in out if not str(d.get("tag", "")).startswith("hp") or d.get("tag") == best]


def f1(x):
    return "–" if x is None else f"{x:.1f}"


def main() -> None:
    L = ["# Resultados (gerado automaticamente por `scripts/summarize_results.py`)", "",
         "Todos os números vêm de `results/*.json`, produzidos pelos scripts na máquina do utilizador "
         "[VERIFIED]. EK-100 validação oficial, τ_a = 1 s, mean top-5 recall (%), salvo indicação.", ""]

    # ---- anticipation table ----
    L += ["## Antecipação (\"o quê\", protocolo oficial)", "",
          "| Modelo | Verbo | Nome | Ação | Ação unseen | Ação tail | seeds |", "|---|---|---|---|---|---|---|"]
    for d in load("cycle1_label_baselines_tau1.json"):
        for name, key in (("Prior (sem visão)", "prior"), ("Markov, ação anterior verdadeira (oráculo, sem visão)", "markov"),
                          ("Markov com contexto baralhado (controlo)", "markov_shuffled_context")):
            r = d["results"][key]
            L.append(f"| {name} | {f1(r['overall']['verb_mcr@5'])} | {f1(r['overall']['noun_mcr@5'])} | "
                     f"{f1(r['overall']['action_mcr@5'])} | {f1(r['unseen']['action_mcr@5'])} | "
                     f"{f1(r['tail']['action_mcr@5'])} | – |")
    groups: dict[str, list] = {}
    for d in load("cycle3_*_seed*.json"):
        groups.setdefault(d["tag"], []).append(d)
    for tag, runs in sorted(groups.items()):
        def ms(get):
            v = np.array([get(r) for r in runs])
            return f"{v.mean():.1f}" + (f" ± {v.std():.1f}" if len(v) > 1 else "")
        g = lambda k: (lambda r: r["results_tau1"]["logit_adjusted"]["overall"][k])
        L.append(f"| Transformer causal [{tag}] + logit adj. (verbo/nome das cabeças próprias) | {ms(g('verb_mcr@5'))} | {ms(g('noun_mcr@5'))} | "
                 f"{ms(g('action_mcr@5'))} | {ms(lambda r: r['results_tau1']['logit_adjusted']['unseen']['action_mcr@5'])} | "
                 f"{ms(lambda r: r['results_tau1']['logit_adjusted']['tail']['action_mcr@5'])} | {len(runs)} |")
    fus: dict[str, list] = {}
    for d in load("cycle4_fusion_*_seed*.json"):
        fus.setdefault(d["tag"], []).append(d)
    for tag, runs in sorted(fus.items()):
        for key, name in (("direct", "direto (verbo/nome = soma das ações)"), ("fused_best", "**+ reconhecer-depois-transitar (fusão)**")):
            vals = {lv: np.array([r["results"][key][lv]["overall"] for r in runs]) for lv in ("verb", "noun", "action")}
            un = np.array([r["results"][key]["action"]["unseen"] for r in runs])
            ta = np.array([r["results"][key]["action"]["tail"] for r in runs])
            fmt = lambda v: f"{v.mean():.1f}" + (f" ± {v.std():.1f}" if len(v) > 1 else "")
            L.append(f"| [{tag}] {name} | {fmt(vals['verb'])} | {fmt(vals['noun'])} | {fmt(vals['action'])} | "
                     f"{fmt(un)} | {fmt(ta)} | {len(runs)} |")
    L += ["| RU-LSTM (literatura, arXiv 2306.16682) | 27.8 | 30.8 | 14.0 | – | – | – |", ""]
    L += ["Nota: as linhas \"cabeças próprias\" usam as saídas de verbo e nome do modelo. As linhas \"direto\" e \"fusão\" "
          "obtêm verbo e nome somando as probabilidades das ações (como o RU-LSTM). As ações são iguais nas duas; "
          "a soma dá verbos bastante melhores. Os hiperparâmetros (época, τ, λ) foram escolhidos nos vídeos de afinação, "
          "nunca na validação.", ""]

    for tag, runs in sorted(fus.items()):
        r = runs[0]
        L += [f"Fusão [{tag}] seed 0: melhor = {r['best']['kind']}, λ = {r['best']['lambda']}, τ = {r['best']['tau']}; "
              f"reconhecimento do contexto na validação: top-1 {r['context_recognition_val']['top1']:.1f}%, "
              f"top-5 {r['context_recognition_val']['top5']:.1f}%.", ""]

    # ---- horizon ----
    if groups:
        L += ["## Curva de horizonte (RQ2): ação MCR@5 vs τ_a (seed 0)", ""]
        taus = ["0.25", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5"]
        L += ["| Modelo | " + " | ".join(f"{t} s" for t in taus) + " |", "|---|" + "---|" * len(taus)]
        for tag, runs in sorted(groups.items()):
            h = runs[0]["horizon_action_mcr@5"]
            L.append(f"| {tag} | " + " | ".join(f1(h[t]) for t in taus) + " |")
        L.append("")

    # ---- hyperparameter search (cycle 8) ----
    hs = paths.RESULTS / "cycle8_hparam_search.json"
    if hs.exists():
        h = json.loads(hs.read_text())
        L += ["## Pesquisa de hiperparâmetros (ciclo 8, seed 0)", "",
              "Escolha só pela ação MCR@5 (com logit adjustment) nos vídeos de afinação. A validação fica ao lado "
              "para leitura, nunca para escolher.", "",
              "| Run | d | camadas | dropout | input drop. | lr | épocas | smoothing | wd | afinação ação | val verbo | val nome | val ação |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted([r for r in h["runs"] if not r.get("failed")], key=lambda r: -r["tune_la_action_mcr@5"]):
            c = r["config"]
            L.append(f"| {r['tag']}{' ★' if r['tag'] == h['best']['tag'] else ''} | {c['d-model']} | {c['layers']} | {c['dropout']} | "
                     f"{c['input-dropout']} | {c['lr']} | {c['epochs']} | {c['label-smoothing']} | {c['wd']} | "
                     f"{f1(r['tune_la_action_mcr@5'])} | {f1(r['val']['verb'])} | {f1(r['val']['noun'])} | {f1(r['val']['action'])} |")
        L.append("")

    # ---- conformal what ----
    for d in load("cycle5_conformal_*_seed0.json"):
        L += [f"## Conformal \"o quê\" [{d['tag']}] — calibração permutável ({d['splits']} divisões por vídeo)", "",
              "| Nível | Método | alvo | cobertura | tamanho médio | cobertura unseen | cobertura tail |",
              "|---|---|---|---|---|---|---|"]
        for r in d["exchangeable"]:
            L.append(f"| {r['level']} | {r['method'].upper()} | {1 - r['alpha']:.0%} | {r['coverage'][0]:.3f} ± {r['coverage'][1]:.3f} | "
                     f"{r['size'][0]:.1f} | {r['cov_unseen'][0]:.3f} | {r['cov_tail'][0]:.3f} |")
        L += ["", f"### Ciclo de validação online [{d['tag']}] (calibrado nos participantes do treino → validação em ordem temporal)", "",
              "| Nível | alvo | estático: cobertura / tamanho | ACI γ=0.005 + atualização: cobertura / tamanho | ACI γ=0.02 fixo: cobertura / tamanho |",
              "|---|---|---|---|---|"]
        for r in d["shift_online"]:
            L.append(f"| {r['level']} | {1 - r['alpha']:.0%} | {r['static_coverage']:.3f} / {r['static_mean_size']:.1f} | "
                     f"{r['aci_g0.005_update_coverage']:.3f} / {r['aci_g0.005_update_mean_size']:.1f} | "
                     f"{r['aci_g0.02_fixed_coverage']:.3f} / {r['aci_g0.02_fixed_mean_size']:.1f} |")
        L.append("")

    # ---- when ----
    for d in load("cycle6_when_*_seed0.json"):
        L += [f"## \"Quando\" [{d['tag']}] — tempo até à próxima ação, intervalos CQR", "",
              f"Amostras a 1 Hz: treino {d['n_samples']['train_sub']}, afinação {d['n_samples']['tune']}, "
              f"validação {d['n_samples']['val']} ({d['val_censored_pct']:.1f}% censuradas a ≥ 8 s). "
              f"MCR@5 da próxima ação a qualquer instante: {d['next_action_mcr@5_any_time']:.1f}.", "",
              "| alvo | Modelo | cobertura | largura média (s) | largura se Δ<1 s | largura se Δ>4 s | MAE mediana (s) |",
              "|---|---|---|---|---|---|---|"]
        for alpha, agg in d["results"].items():
            for name in ("marginal", "elapsed_oracle", "video_model"):
                r = agg[name]
                L.append(f"| {1 - float(alpha):.0%} | {name} | {r['coverage']:.3f} | {r['width']:.2f} | "
                         f"{r['width_imminent_lt1s']:.2f} | {r['width_far_gt4s']:.2f} | {r['mae_median_uncensored']:.2f} |")
            o = agg["online"]
            L.append(f"| {1 - float(alpha):.0%} | online (calibrado no treino): estático → ACI | "
                     f"{o['static_coverage']:.3f} → {o['aci_coverage']:.3f} | {o['static_width']:.2f} → {o['aci_width']:.2f} | | | |")
        if "imminence" in d:
            L += ["", "**Iminência** — \"começa uma ação nos próximos X s?\" (AUROC: 0,5 = acaso; Brier: menor é melhor)", "",
                  "| X | taxa de positivos | AUROC vídeo | AUROC tempo decorrido (oráculo) | Brier vídeo | Brier oráculo | Brier marginal |",
                  "|---|---|---|---|---|---|---|"]
            for thr, r in d["imminence"].items():
                L.append(f"| {thr} s | {r['positive_rate']:.3f} | {r['auroc_video_model']:.3f} | {r['auroc_elapsed_oracle']:.3f} | "
                         f"{r['brier_video_model']:.4f} | {r['brier_elapsed_oracle']:.4f} | {r['brier_marginal']:.4f} |")
        L.append("")

    out = paths.REPO_ROOT / "docs" / "RESULTS.md"
    out.write_text("\n".join(L) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
