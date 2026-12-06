"""Numerical check of Theorems A-C (linear encoder z = M s, whitened state s).
G = M^T M, optimal prediction loss tr(GQ), entropy = 0.5 logdet G + const."""
import json, numpy as np
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

K, sig2, lam = 12, 1.0, 4.0; beta = lam / 2

def gstar(Q):
    w, V = np.linalg.eigh(Q)
    f = lambda nu: np.sum(beta / (w + nu)) - K * sig2
    nu = brentq(f, -w.min() + 1e-12, -w.min() + 1e7, xtol=1e-14)
    return (V * (beta / (w + nu))) @ V.T

def deff(G):
    e = np.linalg.eigvalsh(G); return e.sum()**2 / (len(e) * (e**2).sum())

def train(Q, R, mu_enc, rng, dec_physics=False, steps=6000, lr=0.02):
    """Gradient descent directly on M (not on G), trace constraint by renormalising.
    dec_physics: jointly train a linear decoder W with loss ||W M - C||^2 + physics on W M."""
    M = np.eye(K) + 0.05 * rng.standard_normal((K, K))
    C = np.eye(K); W = np.eye(K)
    for _ in range(steps):
        Qe = Q + mu_enc * R
        grad = 2 * M @ Qe - 2 * beta * np.linalg.inv(M).T
        if dec_physics:
            # solve the decoder to optimality at each step (profiled loss)
            W = np.linalg.solve(M @ M.T, M @ (np.linalg.solve(np.eye(K) + R, C)).T).T
            E = W @ M
            grad = grad + 2 * W.T @ ((E - C) + R @ E)
        M -= lr * grad
        M *= np.sqrt(K * sig2 / np.sum(M**2))
    return M.T @ M

def rand_psd(rng, lo, hi):
    V, _ = np.linalg.qr(rng.standard_normal((K, K)))
    return (V * rng.uniform(lo, hi, K)) @ V.T

rows = {"gd_vs_closed": [], "dec_vs_none": [], "bound_ok": [], "mono_ok": [], "iso_loss_ratio": []}
for seed in range(20):
    rng = np.random.default_rng(seed)
    Q, R = rand_psd(rng, 0.2, 1.0), rand_psd(rng, 0.0, 1.0)
    G0 = gstar(Q)
    rows["gd_vs_closed"].append(float(np.linalg.norm(train(Q, R, 0, rng) - G0) / np.linalg.norm(G0)))
    rows["dec_vs_none"].append(float(np.linalg.norm(train(Q, R, 0, rng, True) - G0) / np.linalg.norm(G0)))
    w = np.linalg.eigvalsh(Q); D = w.max() - w.min(); g = np.linalg.eigvalsh(G0)
    if beta > sig2 * D:
        rows["bound_ok"].append(bool(g.max()/g.min() <= beta/(beta - sig2*D) + 1e-9))
    t = [np.trace(gstar(Q + m*R) @ R) for m in np.linspace(0, 10, 30)]
    rows["mono_ok"].append(bool(np.all(np.diff(t) <= 1e-9)))
    rows["iso_loss_ratio"].append(float(w.min() / w.mean()))

mus = np.linspace(0, 10, 21); iso = 0.5 * np.eye(K)
enc, dec, enc_gd, dec_gd = [], [], [], []
rng = np.random.default_rng(0)
R = (lambda V: (V * np.linspace(0, 1, K)) @ V.T)(np.linalg.qr(rng.standard_normal((K, K)))[0])
for m in mus:
    enc.append(deff(gstar(iso + m*R))); dec.append(deff(gstar(iso)))
for m in mus[::4]:
    enc_gd.append(deff(train(iso, R, m, np.random.default_rng(1), lr=0.01)))
    dec_gd.append(deff(train(iso, m*R, 0, np.random.default_rng(1), True, lr=0.005, steps=12000)))
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.plot(mus, enc, "C3", label="encoder physics (closed form)")
ax.plot(mus[::4], enc_gd, "C3o", label="encoder physics (gradient descent)")
ax.plot(mus, dec, "C0", label="decoder physics (closed form)")
ax.plot(mus[::4], dec_gd, "C0s", label="decoder physics (joint training)")
ax.set_xlabel(r"physics weight $\mu$"); ax.set_ylabel(r"$d_{\rm eff}(G)$"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figs/fig_theory_check.png", dpi=200)
s = {"n_instances": 20, "K": K,
     "max_rel_err_gd_vs_closed_form": max(rows["gd_vs_closed"]),
     "max_rel_err_decoder_physics_vs_no_physics": max(rows["dec_vs_none"]),
     "condition_bound_holds": f'{sum(rows["bound_ok"])}/{len(rows["bound_ok"])}',
     "monotonicity_holds": f'{sum(rows["mono_ok"])}/{len(rows["mono_ok"])}',
     "median_bestloss_over_isotropic_loss": float(np.median(rows["iso_loss_ratio"])),
     "deff_encoder_mu0_to_mu10": [enc[0], enc[-1]], "enc_gd": enc_gd, "dec_gd": dec_gd}
print(json.dumps(s, indent=1)); json.dump(s, open("ext/theory_check.json", "w"), indent=1)
