"""
aggregate_seeds.py
Compare the reconstruction models across training seeds.

  python aggregate_seeds.py --dirs eval_test_v2 eval_test_v2_s43 eval_test_v2_s44 --seeds 42 43 44

Each directory is the output of evaluate_test_v2.py for one training seed (it holds per_sample_<model>.csv).
Prints and saves seed_summary.md / seed_summary.csv:
  1. per model: the three seed values, mean, standard deviation (n-1) and range for PSNR box, SSIM box, PSNR occluded
  2. model E minus every other model, per seed and on average, and whether E wins in EVERY seed
  3. per occlusion level: mean +/- SD over seeds for PSNR box and SSIM box
With 3 seeds the standard deviation is itself rough; read it as an indication, not a confidence interval.
"""
import os, re, glob, argparse, csv
import numpy as np
import pandas as pd

NAMES = {"Occluded_input": "Input", "Model_A_Base_UNet": "A", "Model_B_Mask_UNet": "B", "Model_C_ROI_UNet": "C",
         "Model_D_Enhanced_UNet": "D", "Model_E_Advanced_UNet": "E"}
METRICS = ["psnr_box", "ssim_box", "psnr_occ"]


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "per_sample_*.csv")):
        k = re.search(r"per_sample_(.*)\.csv", os.path.basename(f)).group(1)
        if k in NAMES:
            out[NAMES[k]] = pd.read_csv(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="seed_summary")
    a = ap.parse_args()
    seeds = a.seeds or list(range(len(a.dirs)))
    assert len(seeds) == len(a.dirs)
    runs = [load(d) for d in a.dirs]
    models = [m for m in ["Input", "A", "B", "C", "D", "E"] if all(m in r for r in runs)]
    missing = [m for m in ["A", "B", "C", "D", "E"] if m not in models]
    if missing:
        print("not found in every directory (skipped):", missing)
    val = {(m, s, k): runs[i][m][k].mean() for m in models for i, s in enumerate(seeds) for k in METRICS}
    lines, rows = [], []
    lab = {"psnr_box": "PSNR box (dB)", "ssim_box": "SSIM box", "psnr_occ": "PSNR occluded (dB)"}
    for k in METRICS:
        fm = "{:.3f}" if k == "ssim_box" else "{:.2f}"
        lines += [f"\n### {lab[k]} - per seed, mean and standard deviation over seeds\n",
                  "| Model | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | SD | min-max |",
                  "|---|" + "---|" * (len(seeds) + 3)]
        for m in models:
            v = np.array([val[(m, s, k)] for s in seeds])
            lines.append(f"| {m} | " + " | ".join(fm.format(x) for x in v) + f" | {fm.format(v.mean())} | "
                         f"{('{:.3f}' if k == 'ssim_box' else '{:.2f}').format(v.std(ddof=1)) if len(v) > 1 else '-'} | {fm.format(v.min())}-{fm.format(v.max())} |")
            rows.append(dict(table="per_model", metric=k, model=m, **{f"seed_{s}": x for s, x in zip(seeds, v)}, mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan))
    lines += ["\n### Model E minus each other model (positive = E better)\n",
              "| Comparison | Metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | E better in every seed? |",
              "|---|---|" + "---|" * (len(seeds) + 2)]
    for o in [m for m in models if m != "E"]:
        for k in METRICS:
            d = np.array([val[("E", s, k)] - val[(o, s, k)] for s in seeds])
            fm = "{:+.3f}" if k == "ssim_box" else "{:+.2f}"
            lines.append(f"| E - {o} | {lab[k]} | " + " | ".join(fm.format(x) for x in d) + f" | {fm.format(d.mean())} | {'yes' if (d > 0).all() else 'NO'} |")
            rows.append(dict(table="E_minus", metric=k, model=o, **{f"seed_{s}": x for s, x in zip(seeds, d)}, mean=d.mean(), sd=d.std(ddof=1) if len(d) > 1 else np.nan))
    levels = sorted(runs[0]["E"].level.unique())
    for k in ["psnr_box", "ssim_box"]:
        fm = "{:.3f}" if k == "ssim_box" else "{:.2f}"
        lines += [f"\n### {lab[k]} by occlusion level - mean +/- SD over seeds\n", "| Model | " + " | ".join(f"{int(L)}%" for L in levels) + " |", "|---|" + "---|" * len(levels)]
        for m in models:
            cells = []
            for L in levels:
                v = np.array([runs[i][m].loc[runs[i][m].level == L, k].mean() for i in range(len(seeds))])
                cells.append(fm.format(v.mean()) + " +/- " + fm.format(v.std(ddof=1) if len(v) > 1 else 0))
                rows.append(dict(table=f"by_level_{k}", metric=k, model=m, level=int(L), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan))
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines) + "\n"
    open(a.out + ".md", "w").write(txt)
    pd.DataFrame(rows).to_csv(a.out + ".csv", index=False)
    print(txt); print(f"saved {a.out}.md and {a.out}.csv")


if __name__ == "__main__":
    main()
