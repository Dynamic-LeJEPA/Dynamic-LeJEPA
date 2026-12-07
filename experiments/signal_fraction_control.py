"""Positive/negative controls for the posterior signal-fraction diagnostic
(dlejepa.vae.vae_latent_stats) on posteriors whose answer is known."""
import json, numpy as np, torch
from dlejepa.vae import vae_latent_stats

N, K = 5000, 64
g = torch.Generator().manual_seed(0)
x = torch.randn(N, K, generator=g)
def case(name, mu, var):
    f = lambda c: (mu[c], torch.log(torch.full((len(c), K), var)))
    r = vae_latent_stats(f, np.arange(N), "cpu")
    return {"case": name, "design_signal_fraction": float(mu.var(0).mean() / (mu.var(0).mean() + var)),
            "signal_fraction": r["signal_fraction_mean"], "mu_d_eff": r["mu_d_eff"], "kl_mean": r["kl_mean"]}
rank1 = torch.randn(N, 1, generator=g) @ torch.ones(1, K)
out = [case("healthy: mu ~ N(0,I) full rank, sigma^2=0.1", 0.95 * x, 0.1),
       case("intermediate: Var(mu)=0.25, sigma^2=0.75", 0.5 * x, 0.75),
       case("collapse under noise floor: Var(mu)~0, sigma^2=1", 0.02 * x, 1.0),
       case("rank-1 collapse of the signal: Var(mu)=1 but one direction, sigma^2=0.1", rank1, 0.1)]
for r in out: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
json.dump(out, open("results/signal_fraction_control.json", "w"), indent=1)
