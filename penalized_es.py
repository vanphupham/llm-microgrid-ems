"""Re-tune the best program of every run with a penalty on infeasible commands, then report cost and violations.

The simulator clips infeasible commands for free, so a cost-only score can hide them. Here the numbers theta of each
run's best program are re-tuned with the same (1+1)-ES as the notebook (500 evaluations, same bounds) on

    J'(theta) = J(theta) + rho * clipped energy (kWh/day)      on the 8 training weeks,

and cost and violations are measured on the 12 unseen test weeks.

Violation metrics (an hour counts only if more than 1 kW had to be clipped):
  pow_%       hours with |p_bat| > battery rating or p_dg outside [0, DG rating]
  soc_%       hours in which the battery command would push SOC outside [soc_min, soc_max]
  clip_kWh/d  clipped energy, sum |requested - applied| per day

Usage (after the search runs of the notebook exist in outputs/runs/):
    python penalized_es.py                       # rho = 0.05 $/kWh, model qwen3:14b
    python penalized_es.py --rho 0 0.05 0.2 --model qwen3:14b
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(EMS_DEMO_LLM="0", EMS_MODEL="mock", MPLBACKEND="Agg")

# ------------------------------------------------------------- load the notebook definitions (Sections 0-5)
g = {"display": print}
for c in json.load(open(ROOT / "llm_ems.ipynb"))["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if src.startswith("def hindsight_lp"):
        break
    src = src.replace("plt.show()", "plt.close('all')").replace(
        "from IPython.display import Markdown, display", "Markdown = str")
    exec(compile(src, "llm_ems.ipynb", "exec"), g)
mg, TRAIN, TEST = g["mg"], g["TRAIN"], g["TEST"]
TOL = 1.0  # kW


def violations(policy, blocks):
    """Infeasible commands of a policy (see the module docstring); same battery model as the simulator."""
    dt, h, h_pow, h_soc, clip = mg.dt, 0, 0, 0, 0.0
    for b in blocks:
        e = mg.e0
        for t in range(len(b["hour"])):
            obs = {"hour": int(b["hour"][t]), "load": float(b["load"][t]), "pv": float(b["pv"][t]),
                   "wind": float(b["wind"][t]), "net_load": float(b["net"][t]), "price": float(b["price"][t]),
                   "soc": e / mg.e_cap}
            rb, rd = g["_parse_action"](policy(obs))
            pd = min(max(rd, 0.0), mg.pg_max)
            pb_pow = min(max(rb, -mg.pb_max), mg.pb_max)
            if rb >= 0:
                pb = min(rb, mg.pb_max, max(e - mg.e_min, 0.0) * mg.eta_d / dt)
                e -= pb * dt / mg.eta_d
            else:
                pb = max(rb, -mg.pb_max, -max(mg.e_max - e, 0.0) / (mg.eta_c * dt))
                e -= pb * mg.eta_c * dt
            e = min(max(e, mg.e_min), mg.e_max)
            h += 1
            h_pow += abs(rb - pb_pow) > TOL or abs(rd - pd) > TOL
            h_soc += abs(pb_pow - pb) > TOL
            clip += (abs(rb - pb) + abs(rd - pd)) * dt
    return {"pow_%": 100 * h_pow / h, "soc_%": 100 * h_soc / h, "clip_kWh/d": clip / (h * dt / 24)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rho", type=float, nargs="+", default=[0.05], help="penalty in $/kWh of clipped energy")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--evals", type=int, default=500)
    args = ap.parse_args()

    prefix = args.model.replace(":", "-").replace("/", "-")
    runs = sorted(d for d in (ROOT / "outputs" / "runs").glob(f"{prefix}_*")
                  if re.fullmatch(rf"{re.escape(prefix)}_(gfo|llm)_s\d+", d.name) and (d / "summary.json").exists())
    assert runs, f"no finished runs of {args.model} in outputs/runs/ (run the notebook search first)"

    out = {}
    for d in runs:
        name = d.name[len(prefix) + 1:]
        src = g["normalise"](json.loads((d / "summary.json").read_text())["best_code"])
        tpl, th0 = g["parametrise"](src)
        pol, ns = g["compile_policy"](tpl)
        lo, hi, _ = g["param_bounds"](src, th0)
        lo, hi = np.minimum(lo, th0), np.maximum(hi, th0)

        def measure(th):
            ns["_p"] = th
            return dict(train=g["simulate"](pol, TRAIN)["cost"], test=g["simulate"](pol, TEST)["cost"],
                        **violations(pol, TEST))

        out[name] = {"as found": measure(th0)}
        for rho in args.rho:
            def objective(th, rho=rho):
                ns["_p"] = th
                c = g["score"](pol)
                return c + rho * violations(pol, TRAIN)["clip_kWh/d"] if np.isfinite(c) and rho else c
            th, *_ = g["one_plus_one_es"](objective, th0, args.evals, 0.1, 0.05, np.random.default_rng(0),
                                          objective(th0), lo=lo, hi=hi)
            out[name][f"rho={rho:g}"] = measure(th)
            print(name, f"rho={rho:g}", {k: round(v, 2) for k, v in out[name][f"rho={rho:g}"].items()}, flush=True)

    (ROOT / "outputs" / "paper").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "paper" / "penalized_es.json").write_text(json.dumps(out, indent=1))
    keys = ["train", "test", "clip_kWh/d", "soc_%", "pow_%"]
    print("\nmean ± SD over runs (cost in $/day, violations on the test weeks)")
    print(f"{'mode':5s} {'theta':10s}" + "".join(f"{k:>16s}" for k in keys))
    for mode in ("llm", "gfo"):
        for cfg in ["as found"] + [f"rho={r:g}" for r in args.rho]:
            a = np.array([[out[n][cfg][k] for k in keys] for n in out if n.startswith(mode)])
            if len(a):
                sd = a.std(0, ddof=1) if len(a) > 1 else np.zeros(len(keys))
                print(f"{mode:5s} {cfg:10s}" + "".join(f"{m:9.2f} ± {s:5.2f}" for m, s in zip(a.mean(0), sd)))


if __name__ == "__main__":
    main()
