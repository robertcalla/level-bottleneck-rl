"""
Experimento piloto

Exp. A  Deteccao estrutural: w(v) (betweenness) vs gargalos anotados B*  (Sec. 3.5/3.6, Eq. 6-8)
Exp. B  Agentes: aleatorio, A*, PPO (beta=0) e PPO+ICM  (Sec. 6.2)
        -> taxa de sucesso, curvas de aprendizado, entropia de visitacao (Eq. 9)
        -> deteccao combinando topologia e comportamento: s(v) = w(v) * rho(v)
Exp. C  Correcao: busca gulosa sobre a acao "remove_blockage" (Sec. 3.4),
        reducao da centralidade no gargalo (analogo da Eq. 10 com w no lugar de tau)

Uso:  python run_experiments.py                 (completo, ~20-40 min em CPU)
      python run_experiments.py --steps 30000 --seeds 1   (rapido, ~3 min)
"""
import argparse
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import maps
import graph_metrics as gm
from ppo_icm import train, rollout_eval

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def draw_grid(ax, grid, values, title, B=(), flagged=(), path=(), start=None, exit_=None,
              cmap="viridis", log=False):
    v = np.array(values, dtype=float)
    if log:
        v = np.log1p(v)
    v = np.where(grid == 1, np.nan, v)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#444444")
    ax.imshow(v, cmap=cm)
    for (i, j) in flagged:
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=2))
    for (i, j) in B:
        ax.text(j, i, "B", ha="center", va="center", color="white", fontsize=8, weight="bold")
    if path:
        ys, xs = zip(*path)
        ax.plot(xs, ys, color="white", lw=1, alpha=.8)
    if start is not None:
        ax.text(start[1], start[0], "S", ha="center", va="center", color="cyan", fontsize=8, weight="bold")
    if exit_ is not None:
        ax.text(exit_[1], exit_[0], "E", ha="center", va="center", color="orange", fontsize=8, weight="bold")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def exp_a():
    print("== Exp. A: centralidade estrutural w(v)")
    res = {}
    fig, axes = plt.subplots(1, len(maps.MAPS), figsize=(4.2 * len(maps.MAPS), 4))
    for ax, name in zip(axes, maps.MAPS):
        grid, s, e, B = maps.load(name)
        w = gm.betweenness_map(grid)
        flagged = gm.flag_zscore(w)
        p, r, f1 = gm.prf(flagged, B)
        pk = gm.precision_at_k(w, B)
        res[name] = dict(precision=p, recall=r, f1=f1, precision_at_k=pk,
                         n_flagged=len(flagged), n_truth=len(B))
        print(f"  {name:13s} P={p:.2f} R={r:.2f} F1={f1:.2f} P@k={pk:.2f} marcadas={len(flagged)}")
        draw_grid(ax, grid, w, f"{name}: w(v)  (vermelho = marcado, z>=2)", B, flagged, start=s, exit_=e)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_centralidade.png"), dpi=150)
    plt.close(fig)
    return res


def exp_b(steps, seeds, beta_icm):
    print("== Exp. B: agentes")
    configs = {"PPO (beta=0)": 0.0, f"PPO+ICM (beta={beta_icm})": beta_icm}
    res, curves, heat = {}, {}, {}
    for name in maps.MAPS:
        grid, s, e, B = maps.load(name)
        ms = maps.MAX_STEPS[name]
        w = gm.betweenness_map(grid)
        res[name], curves[name], heat[name] = {}, {}, {}

        def summarize(label, sr, ml, visits, rho):
            Hh, Hn, cov = gm.visitation_entropy(visits, grid)
            score = np.where(np.isnan(w), np.nan, w * rho)
            p, r, f1 = gm.prf(gm.flag_zscore(score), B)
            return dict(success=sr, ep_len=ml, entropy=Hh, entropy_norm=Hn, coverage=cov,
                        det_precision=p, det_recall=r, det_f1=f1)

        sr, ml, vis, rho = rollout_eval(grid, s, e, ms, None, n_episodes=200)
        res[name]["Aleatorio"] = [summarize("rand", sr, ml, vis, rho)]
        heat[name]["Aleatorio"] = vis
        path = gm.astar_path(grid, s, e)
        vis = np.zeros(grid.shape); rho = np.zeros(grid.shape)
        for c in path:
            vis[c] += 1; rho[c] = 1
        res[name]["A*"] = [summarize("astar", 1.0, len(path) - 1, vis, rho)]
        heat[name]["A*"] = vis
        print(f"  {name}: aleatorio sucesso={res[name]['Aleatorio'][0]['success']:.2f} | A* comprimento={len(path)-1}")

        for label, beta in configs.items():
            res[name][label], curves[name][label] = [], []
            for seed in range(seeds):
                t0 = time.time()
                print(f"  {name} | {label} | seed {seed}")
                ac, curve, train_vis = train(grid, s, e, ms, beta=beta, total_steps=steps, seed=seed)
                sr, ml, vis, rho = rollout_eval(grid, s, e, ms, ac, n_episodes=100)
                m = summarize(label, sr, ml, vis, rho)
                Hh, Hn, cov = gm.visitation_entropy(train_vis, grid)
                m.update(train_entropy_norm=Hn, train_coverage=cov, minutes=(time.time() - t0) / 60)
                res[name][label].append(m)
                curves[name][label].append(curve)
                if seed == 0:
                    heat[name][label] = train_vis
                print(f"    -> sucesso={sr:.2f} compr={ml:.1f} H_norm(treino)={Hn:.3f} cobertura(treino)={cov:.2f}")

    # Figura 2: curvas de aprendizado
    fig, axes = plt.subplots(1, len(maps.MAPS), figsize=(4.5 * len(maps.MAPS), 3.4))
    for ax, name in zip(axes, maps.MAPS):
        for label, runs in curves[name].items():
            x = np.array([c[0] for c in runs[0]])
            y = np.array([[c[1] for c in run] for run in runs])
            k = min(5, y.shape[1])  # media movel (janela de k atualizacoes)
            y = np.array([np.convolve(r, np.ones(k) / k, mode="valid") for r in y])
            x = x[k - 1:]
            ax.plot(x, y.mean(0), label=label)
            if len(runs) > 1:
                ax.fill_between(x, y.min(0), y.max(0), alpha=.2)
        ax.axhline(res[name]["Aleatorio"][0]["success"], ls="--", c="gray", label="Aleatorio")
        ax.set_title(name, fontsize=9); ax.set_xlabel("passos de ambiente"); ax.set_ylabel("taxa de sucesso")
        ax.set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_curvas_aprendizado.png"), dpi=150)
    plt.close(fig)

    # Figura 3: mapas de visitacao
    labels = list(heat[next(iter(heat))].keys())
    fig, axes = plt.subplots(len(maps.MAPS), len(labels), figsize=(3.2 * len(labels), 3.2 * len(maps.MAPS)))
    for r_, name in enumerate(maps.MAPS):
        grid, s, e, B = maps.load(name)
        for c_, label in enumerate(labels):
            draw_grid(axes[r_, c_], grid, heat[name][label], f"{name} | {label}", B, start=s, exit_=e,
                      cmap="magma", log=True)
    fig.suptitle("Visitacao tau(v) (escala log). Aleatorio/A*: avaliacao; PPO: todo o treino (seed 0)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_visitacao.png"), dpi=150)
    plt.close(fig)
    return res, curves


def exp_c():
    print("== Exp. C: correcao gulosa (remove_blockage)")
    res = {}
    fig, axes = plt.subplots(2, len(maps.MAPS), figsize=(4.2 * len(maps.MAPS), 8))
    for k, name in enumerate(maps.MAPS):
        grid, s, e, B = maps.load(name)
        H, W = grid.shape
        w0 = gm.betweenness_map(grid)
        L0 = len(gm.astar_path(grid, s, e)) - 1
        best = None
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                if grid[i, j] != 1:
                    continue
                vert = grid[i - 1, j] == 0 and grid[i + 1, j] == 0
                horiz = grid[i, j - 1] == 0 and grid[i, j + 1] == 0
                if not (vert or horiz):
                    continue  # so cria uma nova passagem entre duas celulas livres
                g2 = grid.copy(); g2[i, j] = 0
                w2 = gm.betweenness_map(g2)
                obj = np.nanmax(w2)
                if best is None or obj < best[0]:
                    best = (obj, (i, j), g2, w2)
        obj, cell, g2, w2 = best
        L1 = len(gm.astar_path(g2, s, e)) - 1
        dB = {str(b): (w2[b] - w0[b]) / w0[b] for b in B}
        res[name] = dict(removed_wall=list(cell), max_w_before=float(np.nanmax(w0)),
                         max_w_after=float(obj), mean_w_B_before=float(np.mean([w0[b] for b in B])),
                         mean_w_B_after=float(np.mean([w2[b] for b in B])),
                         rel_change_w_B=dB, path_len_before=L0, path_len_after=L1)
        print(f"  {name}: remove parede {cell}; max w {np.nanmax(w0):.3f}->{obj:.3f}; "
              f"w medio em B* {res[name]['mean_w_B_before']:.3f}->{res[name]['mean_w_B_after']:.3f}; "
              f"caminho S->E {L0}->{L1}")
        vmax = np.nanmax(w0)
        draw_grid(axes[0, k], grid, w0 / vmax, f"{name}: antes", B, start=s, exit_=e)
        draw_grid(axes[1, k], g2, w2 / vmax, f"{name}: depois (parede {cell} removida)", B,
                  flagged={cell}, start=s, exit_=e)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_correcao.png"), dpi=150)
    plt.close(fig)
    return res


def write_report(a, b, c, args):
    def ms(runs, key):
        v = np.array([r[key] for r in runs])
        return f"{v.mean():.2f}" + (f" ± {v.std():.2f}" if len(v) > 1 else "")

    L = ["# Resultados do experimento piloto", "",
         f"Configuracao: {args.steps} passos por execucao, {args.seeds} seed(s), beta do ICM = {args.beta}.", "",
         "## Exp. A: deteccao estrutural so com w(v) (betweenness), limiar z >= 2", "",
         "| Mapa | Precisao | Recall | F1 | P@k | celulas marcadas / anotadas |", "|---|---|---|---|---|---|"]
    for n, r in a.items():
        L.append(f"| {n} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} | {r['precision_at_k']:.2f} | {r['n_flagged']} / {r['n_truth']} |")
    L += ["", "## Exp. B: agentes (avaliacao com politica estocastica)", "",
          "Deteccao = celulas com s(v) = w(v)·rho(v) no z >= 2, onde rho(v) e a fracao de episodios que passam por v.", "",
          "| Mapa | Agente | Sucesso | Passos/ep. | H norm. (aval.) | Cobertura (aval.) | H norm. (treino) | Cobertura (treino) | Det. P | Det. R | Det. F1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, agents in b.items():
        for ag, runs in agents.items():
            tr = lambda k: ms(runs, k) if k in runs[0] else "-"
            L.append(f"| {n} | {ag} | {ms(runs,'success')} | {ms(runs,'ep_len')} | {ms(runs,'entropy_norm')} | "
                     f"{ms(runs,'coverage')} | {tr('train_entropy_norm')} | {tr('train_coverage')} | "
                     f"{ms(runs,'det_precision')} | {ms(runs,'det_recall')} | {ms(runs,'det_f1')} |")
    L += ["", "## Exp. C: correcao gulosa (acao remove_blockage)", "",
          "| Mapa | Parede removida | max w antes → depois | w medio em B* antes → depois | Caminho S→E antes → depois |",
          "|---|---|---|---|---|"]
    for n, r in c.items():
        L.append(f"| {n} | {tuple(r['removed_wall'])} | {r['max_w_before']:.3f} → {r['max_w_after']:.3f} | "
                 f"{r['mean_w_B_before']:.3f} → {r['mean_w_B_after']:.3f} | {r['path_len_before']} → {r['path_len_after']} |")
    L += ["", "Figuras: `fig1_centralidade.png`, `fig2_curvas_aprendizado.png`, `fig3_visitacao.png`, `fig4_correcao.png`."]
    with open(os.path.join(OUT, "RESULTADOS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--beta", type=float, default=0.05)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch_threads = os.cpu_count() or 4
    import torch
    torch.set_num_threads(torch_threads)
    t0 = time.time()
    a = exp_a()
    c = exp_c()
    b, curves = exp_b(args.steps, args.seeds, args.beta)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(dict(args=vars(args), exp_a=a, exp_b=b, exp_c=c, curves=curves), f, indent=1, default=float)
    write_report(a, b, c, args)
    print(f"Concluido em {(time.time()-t0)/60:.1f} min. Saida em {OUT}")
