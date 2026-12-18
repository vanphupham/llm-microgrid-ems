# Can a Large Language Model Assist in Scheduling Microgrid Operation?

A locally hosted LLM writes a **rule-based energy management (EMS) policy as a short Python program**, and a
gradient-free optimizer tunes the **numbers** in that program. The result is a small, readable policy that sets the
battery and diesel-generator power every hour from current measurements only, with no forecasts and no solver.

<p align="center"><img src="docs/framework.png" width="100%" alt="Proposed framework"></p>

## Highlights

- **11.4 % lower operating cost** than a tuned hand-written rule on unseen test weeks
  (233.4 vs 263.4 $/day), and only **5.6 % above the perfect-foresight LP** bound.
- Runs fully **locally**: Qwen3 14B through [Ollama](https://ollama.com), on a single Mac (M1 Max, 32 GB).
- Starting from an **empty policy**, every run beat the hand-written rule after an average of five LLM samples.
- A penalty on infeasible commands removes **86 % of the clipped energy** at no extra cost.

## Problem

<img src="docs/microgrid.png" width="45%" align="right" alt="Microgrid">

Single-bus, grid-connected microgrid:

| Component | Rating / limits |
|---|---|
| PV | 150 kWp |
| Wind | 264 kW (132 kW measured x 2) |
| Battery (BESS) | ±100 kW, 200 kWh, SOC 0.2-0.9, η = 0.95 |
| Diesel generator | 0-150 kW, 0.15 $/kWh |
| Grid import | 400 kW contract; ToU tariff 0.10 / 0.18 (8-10 h) / 0.25 (17-20 h) $/kWh |
| Grid export | 200 kW, 0.05 $/kWh |

Every hour the policy reads `obs = {hour, load, pv, wind, net_load, price, soc}` and returns `(p_bat, p_dg)`.
The score is the mean operating cost in $/day (import, export, fuel, battery wear, contract penalty, end-of-week
SOC) from a closed-loop hourly simulation. Search: 8 weeks of 2016. Test: 12 unseen weeks of 2017.

<br clear="right">

## Method

1. **The LLM writes the structure.** The prompt holds the task description and two earlier programs from the
   database with their costs, and asks for an improved version (`policy_v2`).
2. **The numbers become parameters.** Every numerical constant in the new program becomes a parameter
   `θ_i` (`_p[i]`); the physical limits stay fixed in the simulator.
3. **Closed-loop evaluation.** The program is run hour by hour on the training weeks; the cost `J(θ)` is its score.
   Code that fails, returns a wrong type or runs longer than 2 s is rejected.
4. **Gradient-free optimization.** A (1+1)-evolution strategy with the 1/5 success rule tunes `θ`
   (500 simulations per program).
5. **Database.** The best program of each structure is stored in one of 3 islands and returns to later prompts.
   The loop runs for 30 generations x 4 programs = 120 LLM samples per run.

The search loop follows the program-search approach of Bosio et al. (2025) and FunSearch (Romera-Paredes et al.,
2024); see [References](#references).

## Results

Operating cost in $/day (lower is better) and infeasible commands on the 12 test weeks.
LLM rows: mean ± SD of 3 runs (seeds 0-2).

| Method | Train | Test | Gap to LP (%) | Clipped (kWh/day) | SOC viol. (% h) | Power viol. (% h) |
|---|---:|---:|---:|---:|---:|---:|
| Grid only | 246.0 | 280.9 | 27.11 | 0.0 | 0.0 | 0.0 |
| Hand-written rule | 243.2 | 271.6 | 22.89 | 100.1 | 8.3 | 0.0 |
| Rule + ES (1000 sim.) | 233.5 | 263.4 | 19.21 | 18.1 | 3.6 | 0.0 |
| LLM only (qwen3:14b) | 204.2 ± 3.0 | 234.2 ± 3.8 | 5.97 ± 1.72 | 254 ± 370 | 27.2 ± 40.9 | 2.9 ± 5.0 |
| **LLM + GFO (qwen3:14b)** | **202.9 ± 3.1** | **233.4 ± 3.4** | **5.62 ± 1.53** | **37 ± 48** | **8.0 ± 10.7** | **2.4 ± 4.2** |
| LP (perfect foresight) | 191.8 | 221.0 | 0.00 | 0.0 | 0.0 | 0.0 |

GFO = (1+1)-ES with a penalty of 0.05 $/kWh on clipped energy (`penalized_es.py`). Clipped energy is the power the
simulator had to cut from infeasible commands.

<p align="center"><img src="docs/best_so_far.png" width="55%" alt="Best training cost vs LLM samples"></p>

**Key findings**

- 98.8 % of the 720 LLM samples were valid programs.
- GFO lowered the cost of 92 % of the programs. A cost-only score hides violations, because the simulator clips
  infeasible commands for free; the penalty cuts the clipped energy by 86 % and SOC-limit commands from 27 % to 8 %
  of the hours.
- The remaining power-limit commands come from one program in which the LLM set the DG limit to 174 kW
  (rating: 150 kW); a longer ES run brings them to zero at the same cost.
- Best single policy (chosen on training cost): **230.8 $/day** on the test weeks, **4.4 %** above the LP.

**Best policy** (effective logic, unused constants removed; numbers tuned by the ES) —
[`results/best_policy.py`](results/best_policy.py):

```python
def policy(obs):
    hour, soc, net = obs["hour"], obs["soc"], obs["net_load"]
    peak = (7.011 <= hour <= 10.448) or (16.175 <= hour <= 20.534)
    # DG covers the net load only in the expensive hours
    p_dg = min(max(net, 0), 149.997) if peak else 0.0
    if soc < 0.3129:                     # low SOC: charge
        p_bat = min(max(net - p_dg, -60.68), 0)
    elif soc > 0.8315:                   # high SOC: discharge
        p_bat = min(max(net - p_dg - 27.658, 0), 60.68)
    elif obs["pv"] + obs["wind"] > obs["load"] * 0.393:   # store
        p_bat = min(max(net - p_dg + 2.791, -60.68), 0)
    else:                                # discharge
        p_bat = min(max(net - p_dg - 2.423, 0), 60.68)
    return p_bat, p_dg
```

## Repository structure

```
llm_ems.ipynb                 # the whole pipeline: spec, prompt, LLM, ES, database, baselines, search, results
run_all.sh                    # headless run of the notebook (full experiment)
penalized_es.py               # re-tunes the best programs with a penalty on infeasible commands
scripts/make_synthetic_data.py# synthetic data file with the required format
data/README.md                # required data format (the measured data are not published)
results/best_policy.py        # best policy found
docs/                         # figures used in this README
```

## Getting started

**Requirements:** Python 3.10+ and, for the search, [Ollama](https://ollama.com) with a model such as `qwen3:14b`.

```bash
git clone https://github.com/vanphupham/llm-microgrid-ems.git
cd llm-microgrid-ems
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**1. Data.** Put your file at `data/historical_data.csv` following [data/README.md](data/README.md), or create a
synthetic one (results will differ from the table above):

```bash
python scripts/make_synthetic_data.py
```

**2. Quick offline test** (fake LLM, about one minute):

```bash
EMS_MODEL=mock EMS_GENS=2 EMS_SEEDS="0" EMS_MODES="gfo" EMS_TAG=smoke bash run_all.sh
```

**3. Full experiment** (3 seeds x 2 modes x 120 LLM samples, about 4 h on an M1 Max):

```bash
ollama pull qwen3:14b
bash run_all.sh
python penalized_es.py --rho 0.05
```

Results are written to `outputs/`: `results_summary.md`, `paper/` (tables, figures, schedules) and one folder per
run in `runs/`. You can also open `llm_ems.ipynb` in Jupyter or VS Code and run it cell by cell.

Settings are environment variables (or the first code cell of the notebook):

| Variable | Default | Meaning |
|---|---|---|
| `EMS_MODEL` | `qwen3:14b` | Ollama model; `mock` = offline test |
| `EMS_MODES` | `gfo llm` | `gfo` = LLM + GFO, `llm` = LLM only |
| `EMS_SEEDS` | `0 1 2` | random seeds |
| `EMS_GENS`, `EMS_BATCH` | `30`, `4` | generations, programs per generation |
| `EMS_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `EMS_DATA_CSV` | `data/historical_data.csv` | data file |

LLM-generated code is checked (only `math` and `numpy`, no files, network or `eval`) and run in a restricted
namespace with a time limit. This is a safeguard for experiments, not a security sandbox.

## References

1. L. Bosio et al., "Combining Large Language Models and Gradient-Free Optimization for Automatic Control Policy
   Synthesis," arXiv:2510.00373, 2025.
2. B. Romera-Paredes et al., "Mathematical discoveries from program search with large language models,"
   *Nature*, vol. 625, pp. 468-475, 2024.
3. A. Yang et al., "Qwen3 technical report," arXiv:2505.09388, 2025.
4. H.-G. Beyer and H.-P. Schwefel, "Evolution strategies - A comprehensive introduction," *Natural Computing*,
   vol. 1, pp. 3-52, 2002.

## Citation

This work was presented as a poster. If you use the code, please cite:

```bibtex
@misc{pham2026llmems,
  author = {Pham, Van Phu},
  title  = {Can a Large Language Model Assist in Scheduling Microgrid Operation?},
  year   = {2026},
  note   = {Poster, Soonchunhyang University},
  url    = {https://github.com/vanphupham/llm-microgrid-ems}
}
```

## License

Code: [MIT](LICENSE). The measured data are not included.
