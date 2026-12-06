"""Closed-loop evaluation of frozen Phase 3 checkpoints. Resumable (one JSON per model)."""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dlejepa.configs import Phase3Config
from dlejepa.data_mimicgen import load_mimicgen, encode_frames
from dlejepa.metrics import compute_effective_dim_from_embeddings
from dlejepa.train import build_phase3_models
from dlejepa.closed_loop import Sim
from dlejepa.planning_check import check_planning_eval

MODES = ["no_physics", "decoder_physics", "encoder_physics"]
PUBLISHED_DEFF = {"no_physics": 0.1846, "decoder_physics": 0.1740, "encoder_physics": 0.1380}
PLANS = ["replay", "cem", "cem_prior", "kinematic", "shuffled", "zero"]


def find_ckpt(root, mode, seed):
    hits = sorted(glob.glob(os.path.join(root, "**", f"ckpt_{mode}_seed{seed}.pt"), recursive=True))
    return hits[0] if hits else None


def load(bundle, cfg, path):
    sd = torch.load(path, map_location=cfg.device, weights_only=False)
    models = build_phase3_models(bundle, cfg, cfg.device)
    for m, k in zip(models, ("encoder", "predictor", "decoder")):
        try:
            m.load_state_dict({n.replace(".n1.", ".norm1.").replace(".n2.", ".norm2."): v for n, v in sd[k].items()})
        except (KeyError, RuntimeError) as e:
            raise SystemExit(f"{path}: cannot load '{k}'.\ncheckpoint keys: {list(sd)}\n"
                             f"first tensors: {list(sd.get(k, {}))[:8]}\n{e}")
        m.eval()
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--anchors", type=int, default=30)
    ap.add_argument("--cache", default="cache/phase3")
    ap.add_argument("--out", default="results_closed_loop")
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--skip-deff-gate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = Phase3Config()
    bundle = load_mimicgen(args.hdf5, cfg, args.cache)
    sim = Sim(args.hdf5)
    t0 = time.time()
    for seed in range(args.seeds):
        for mode in MODES:
            out = os.path.join(args.out, f"{mode}_seed{seed}_k{args.anchors}.json")
            if os.path.exists(out):
                continue
            if time.time() - t0 > args.max_hours * 3600:
                print("time budget reached; re-run to resume"); break
            ck = find_ckpt(args.ckpt_dir, mode, seed)
            if ck is None:
                print("[skip] no checkpoint", mode, seed); continue
            enc, pred, dec = load(bundle, cfg, ck)
            idx = np.random.RandomState(2000 + seed).choice(
                bundle.VAL_FRAMES, min(cfg.eval_frames, len(bundle.VAL_FRAMES)), replace=False)
            deff = compute_effective_dim_from_embeddings(encode_frames(enc, bundle, idx, cfg.device))["d_eff"]
            print(f"{mode} seed {seed}: d_eff {deff:.4f} (published mean {PUBLISHED_DEFF[mode]})")
            if not args.skip_deff_gate and abs(deff - PUBLISHED_DEFF[mode]) > 0.03:
                raise SystemExit("Gate G0 failed: checkpoint/data pipeline does not reproduce d_eff.")
            r = check_planning_eval(enc, pred, dec, bundle, k_anchors=args.anchors,
                                    simulator=sim, device=cfg.device)
            r["d_eff"] = deff
            json.dump(r, open(out, "w"))
            s = r["summary"]
            print("  " + " | ".join(f"{p} {100 * s[p + '/sim_err_m']:.2f}cm" for p in PLANS))
            print("  verdict:", r["verdict"])
    summarize(args.out, args.anchors)


def summarize(out, k):
    res = {}
    for mode in MODES:
        for f in glob.glob(os.path.join(out, f"{mode}_seed*_k{k}.json")):
            seed = int(os.path.basename(f).split("_seed")[1].split("_")[0])
            res.setdefault(mode, {})[seed] = json.load(open(f))["summary"]
    if not res:
        return
    rows, stats = [], {}
    for mode, runs in res.items():
        for p in PLANS:
            sim = np.array([100 * r[p + "/sim_err_m"] for r in runs.values()])
            mod = np.array([r[p + "/model_err"] for r in runs.values()])
            hit = np.array([100 * r[p + "/hit_2cm"] for r in runs.values()])
            rows.append((mode, p, len(sim), mod.mean(), sim.mean(), sim.std(), hit.mean()))
    comps = [("decoder_physics", "encoder_physics"), ("decoder_physics", "no_physics"),
             ("encoder_physics", "no_physics")]
    ps = []
    for a, b in comps:
        if a in res and b in res:
            common = sorted(set(res[a]) & set(res[b]))
            if len(common) >= 5:
                d = [100 * (res[a][s]["cem/sim_err_m"] - res[b][s]["cem/sim_err_m"]) for s in common]
                ps.append((f"{a} - {b}", len(common), float(np.mean(d)), float(wilcoxon(d).pvalue)))
    order = np.argsort([p[3] for p in ps]); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i][3]))
        stats[ps[i][0]] = {"n": ps[i][1], "delta_cm": ps[i][2], "p": ps[i][3], "p_holm": running}
    esc = lambda s: s.replace("_", r"\_")
    with open(os.path.join(out, "tab_closed_loop.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}llrccc@{}}\n\\toprule\nEncoder condition & Planner & seeds & "
                "model error & simulator error (cm) & within 2\\,cm (\\%)\\\\\n\\midrule\n")
        for m, p, n, me, s, sd, h in rows:
            f.write(f"{esc(m)} & {esc(p)} & {n} & {me:.3f} & {s:.2f} $\\pm$ {sd:.2f} & {h:.1f}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\n\\medskip\n")
        for name, v in stats.items():
            f.write(f"\\noindent CEM simulator error, {esc(name)}: $\\Delta={v['delta_cm']:+.2f}$\\,cm, "
                    f"$p_{{\\text{{Holm}}}}={v['p_holm']:.4f}$ ($n={v['n']}$).\\par\n")
    json.dump({"rows": rows, "stats": stats}, open(os.path.join(out, "closed_loop_summary.json"), "w"), indent=1)
    print(open(os.path.join(out, "tab_closed_loop.tex")).read())


if __name__ == "__main__":
    main()
