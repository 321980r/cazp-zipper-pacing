# Coverage-assured zipper pacing (CAZP)

Code and results of the paper

> Ren, Y., Hellinga, B., Wang, J., Shangguan, Q., Fu, T., 2026. Coverage-assured control with sparse connected
> vehicles: Zipper pacing at freeway lane closures. Transportation Research Part C: Emerging Technologies (submitted).

CAZP uses a few human-driven connected vehicles (CVs) as mobile pace setters in the closing lanes of a freeway lane
closure. A CV whose driver accepts a pacing request keeps its lane and caps its speed at a calibrated fraction of the
speed of the lane it merges into, at most 20 km/h below it. A coverage rule keeps the closing lanes paced, and a Poisson
model predicts how often a closing lane has a pacer. The repository contains the SUMO test bed, CAZP and the eight
benchmark strategies, the experiments, the analysis, the SUMO networks of the three closure configurations, the tuned
parameters and the key results of the paper. The run records (8774 runs, about 0.6 GB) are not included; they will be
deposited in a public repository upon acceptance of the paper and are available from the corresponding authors on
request until then.

## Contents

| Path | Content |
|---|---|
| `closures.py` | Closure configurations I-III and the build of their SUMO networks |
| `policy.py` | CAZP and the benchmark strategies that act on individual vehicles |
| `runs.py` | Run specification, simulation of one run, parallel execution |
| `experiments.py` | Experiment blocks and the tuning rule |
| `analysis.py` | Figs. 2-8 and the key numbers of the paper from the run records |
| `sim/` | SUMO test bed: demand, simulation loop, VSL-S and CV speed pacing, driver response to posted limits, indicators |
| `networks/` | SUMO networks of configurations I (`seq`), II (`base`) and III (`l43`) |
| `results/` | Design parameters, demands of configuration III, tuned parameters (`tuning/tuned.json`) and the key numbers of the paper (`key_numbers.json`) |
| `figures/` | Figs. 2-8 of the paper (PDF) |

Codes used in the code and in `results/`:

| Code | Meaning |
|---|---|
| `seq`, `base`, `l43` | Configuration I (successive closure, main test bed), II (lanes 2 and 3 end together), III (four-to-three closure) |
| `NC` | No control |
| `CAZP` | CAZP |
| `VSL1` | VSL-S, section-based variable speed limit |
| `VSLL` | VSL-L, lane-based variable speed limits |
| `PACE` | CV speed pacing |
| `EM` | CV early merge |
| `ZMSD` | Zipper-merge sign, shown during backups |
| `CLMS` | CV cooperative merge (CV-enabled cooperative late merge of Algomaiah and Li, 2021) |
| `VSL1_ZMSD`, `VSLL_ZMSD` | VSL-S + zipper sign, VSL-L + zipper sign |
| `CAZP_VSL1` | CAZP + VSL-S |
| `_VH`, `_H`, `_M`, `_L` | Compliance levels Very High, High, Moderate and Low of Hellinga and Mandelzys (2011) |

## Requirements

- Python 3.11 with numpy, scipy and matplotlib (`requirements.txt`)
- SUMO 1.18.0 and the libsumo Python package of the same version. SUMO is located through `SUMO_HOME`, the pip
  package `eclipse-sumo` or a standard installation folder.

Tested on Windows 11 with Python 3.11 and SUMO 1.18.0.

## Reproduction

Install the Python packages with `pip install -r requirements.txt`. Every run is stored once as
`results/runs/<key>.pkl` (`CAZP_RUNS` sets another folder), so a block can be interrupted and resumed. The tuned
parameters are included, so step 1 can be skipped.

1. Tuning on the training seeds (about 6 h with 16 workers):

   ```
   python experiments.py demand_III tuning_gains tuning_benchmarks tuning_clms select --workers=16
   ```

2. Test runs on the test seeds (about 13 h with 16 workers):

   ```
   python experiments.py main zipper_variants ablation_I ablation_II gain pacers acceptance compliance penetration robustness thresholds gain_transfer acceptance_II_III bound_I bound_II_III display_slow --workers=16
   ```

3. Figures and key numbers:

   ```
   python analysis.py
   ```

## Main results

Changes against no control, pooled over the three peak demands, on paired test seeds (`results/key_numbers.json`):

| Result | Value |
|---|---|
| I: CAZP, delay / discharge rate / hard braking | -41.2% / +8.3% / -34.4% |
| I: VSL-L (best benchmark), delay | -27.3% |
| I: CV cooperative merge, delay | -0.1% |
| I: Poisson model, root-mean-square error of the coverage, lane 2 / lane 3 | 0.04 / 0.10 |
| I: CAZP + VSL-S, hard braking | -81.9% |
| II: CAZP / VSL-L, delay | -19.1% / -8.6% |
| III: CAZP / VSL-L, delay | -33.5% / -24.5% |
| Mean of I-III: CAZP / VSL-L, delay | -31.2% / -20.1% |
| Test runs / tuning runs | 6042 / 2732 |

## Licence

MIT, see `LICENSE`.

## Citation

```
@article{Ren2026CAZP,
  author  = {Ren, Yiwei and Hellinga, Bruce and Wang, Junhua and Shangguan, Qiangqiang and Fu, Ting},
  title   = {Coverage-assured control with sparse connected vehicles: Zipper pacing at freeway lane closures},
  journal = {Transportation Research Part C: Emerging Technologies},
  year    = {2026},
  note    = {Submitted}
}
```
