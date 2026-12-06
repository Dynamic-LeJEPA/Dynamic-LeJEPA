"""(A) Which SIGReg+ term fixes correlated collapse (2^3 factorial), (B) a real
Epps-Pulley sliced SIGReg arm, (C) the placement ablation on another task. Resumable."""
import argparse, glob, itertools, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

import dlejepa.train as T
from dlejepa.configs import Phase3Config
from dlejepa.data_mimicgen import load_mimicgen, encode_frames
from dlejepa.sigreg import SIGReg, SIGRegPlus

BaseTrain = T.train_mimicgen_run


class EppsPulleySIGReg(SIGReg):
    """Sliced Epps-Pulley SIGReg as in LeJEPA: fresh random directions, characteristic-function
    distance to N(0,1), 17 quadrature knots on [0, 3]."""
    def forward(self, z):
        self._batch_var = z.var(0).detach().clone()
        self._batch_mean = z.mean(0).detach().clone()
        self._batch_size = len(z)
        A = F.normalize(torch.randn(self.num_projections, self.K, device=z.device), dim=1)
        t = torch.linspace(0, 3, 17, device=z.device)
        phi = torch.exp(-0.5 * t ** 2)
        x = (z @ A.T).unsqueeze(-1) * t
        err = (x.cos().mean(0) - phi) ** 2 + x.sin().mean(0) ** 2
        return (2 * torch.trapz(err * phi, t, dim=1) * len(z)).mean()

    def get_diagnostics(self):
        d = super().get_diagnostics(); d["cov_rank"] = 0.0
        return d


def factorial_variants():
    v = {}
    for cov, pairs, proj in itertools.product((0, 1), repeat=3):
        name = f"v1_cov{cov}_pairs{pairs}_proj{proj}"
        v[name] = dict(corr_pairs=2048 if pairs else 500, corr_weight=1.0 if pairs else 0.1,
                       cov_weight=float(cov), proj_weight=1.0 if proj else 0.1)
    return v


def run_one(bundle, mode, seed, reg_factory, weight, epochs, steps):
    cfg = Phase3Config()
    cfg.sigreg_weight = weight
    old = T.SIGRegPlus
    T.SIGRegPlus = reg_factory
    try:
        r = BaseTrain(mode, seed, bundle, cfg, epochs=epochs, steps=steps, ckpt_dir=None, verbose=False)
    finally:
        T.SIGRegPlus = old
    m = r["final_metrics"]
    return {"mode": mode, "seed": seed, "weight": weight, "d_eff": m["d_eff"],
            "scale_ratio": m["scale_ratio"], "H_ratio": m["H_ratio"],
            "pred_r2": r["prediction"]["r2_neural"], "probe_action_r2": r["probes"]["action_r2"],
            "probe_proprio_r2": r["probes"]["proprio_r2"], "minutes": r["elapsed_minutes"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--stage", choices=["factorial", "lejepa", "task"], required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--ep-weights", type=float, nargs="+", default=[0.02, 0.1, 0.5, 2.0])
    ap.add_argument("--ep-weight", type=float, default=None, help="chosen EP weight for --stage task")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results_reg")
    ap.add_argument("--max-hours", type=float, default=11.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bundle = load_mimicgen(a.hdf5, Phase3Config(), a.cache)
    task = os.path.splitext(os.path.basename(a.hdf5))[0]
    modes3 = ["no_physics", "decoder_physics", "encoder_physics"]
    jobs = []  # (label, mode, seed, factory, weight); seeds outermost so partial results are balanced
    for s in range(a.seeds):
        if a.stage == "factorial":
            for name, kw in factorial_variants().items():
                jobs.append((name, "no_physics", s,
                             lambda K, n, sg, vw, kw=kw: SIGRegPlus(K, n, sg, vw, **kw), 20.0))
        elif a.stage == "lejepa":
            for w in a.ep_weights:
                jobs.append((f"epps_pulley_w{w}", "no_physics", s, EppsPulleySIGReg, w))
        else:
            for m in modes3:
                if a.ep_weight is None:
                    jobs.append(("sigreg_plus", m, s, SIGRegPlus, 20.0))
                else:
                    jobs.append((f"epps_pulley_w{a.ep_weight}", m, s, EppsPulleySIGReg, a.ep_weight))
    t0 = time.time()
    for label, mode, seed, fac, w in jobs:
        f = os.path.join(a.out, f"{task}__{label}__{mode}__seed{seed}__e{a.epochs}.json")
        if os.path.exists(f):
            continue
        if time.time() - t0 > a.max_hours * 3600:
            print("time budget reached; re-run to resume"); break
        r = run_one(bundle, mode, seed, fac, w, a.epochs, a.steps)
        r.update(task=task, variant=label)
        json.dump(r, open(f, "w"))
        print(f"{label:28s} {mode:16s} seed {seed}: d_eff {r['d_eff']:.4f} "
              f"pred_r2 {r['pred_r2']:.3f} ({r['minutes']:.1f} min)", flush=True)
    summarize(a.out)


def summarize(out):
    groups = {}
    for f in glob.glob(os.path.join(out, "*__seed*.json")):
        r = json.load(open(f))
        groups.setdefault((r["task"], r["variant"], r["mode"]), []).append(r)
    esc = lambda s: s.replace("_", r"\_")
    lines = [r"\begin{tabular}{@{}lllrccc@{}}", r"\toprule",
             r"Task & Regularizer & Condition & $n$ & $d_{\rm eff}$ & scale & pred.\ $R^2$\\", r"\midrule"]
    for (t, v, m), rs in sorted(groups.items()):
        c = lambda k: np.array([r[k] for r in rs])
        lines.append(f"{esc(t)} & {esc(v)} & {esc(m)} & {len(rs)} & {c('d_eff').mean():.4f} $\\pm$ "
                     f"{c('d_eff').std():.4f} & {c('scale_ratio').mean():.3f} & {c('pred_r2').mean():.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_regularizer.tex"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
