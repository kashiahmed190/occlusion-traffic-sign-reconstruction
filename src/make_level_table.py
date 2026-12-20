"""
make_level_table.py
Per-occlusion-level table of the final detection + classification results, with paired improvement over
"no reconstruction" and 95% bootstrap CIs (resampling photos).

  python make_level_table.py --csv eval_pipeline_full_v2/per_record_test.csv --main level@0.1 --also level_conf@0.1/0.6

Columns per condition and level: precision, recall, F1 (class must match, IoU 0.5), localisation recall
(box found, class ignored) and classification accuracy among localised signs (tp / loc_tp).
Writes level_table_<split>.csv and level_table_<split>.md next to the input.
"""
import os, csv, argparse
import numpy as np
import pipeline_utils as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="eval_pipeline_full_v2/per_record_test.csv")
    ap.add_argument("--base", default="never")
    ap.add_argument("--main", default="level@0.1")
    ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--R", type=int, default=2000)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    for r in rows:
        for k in ("level", "tp", "fp", "fn", "loc_tp"):
            r[k] = int(r[k])
    stems = sorted({r["stem"] for r in rows}); sid = {s: i for i, s in enumerate(stems)}
    conds = {r["cond"] for r in rows}
    for c in [a.base, a.main] + a.also:
        if c not in conds:
            raise SystemExit(f"condition '{c}' not in the csv; available: {sorted(conds)}")
    levels = sorted({r["level"] for r in rows if r["level"] > 0})
    rng = np.random.default_rng(0)

    def arr(cond, level):
        rr = [r for r in rows if r["cond"] == cond and (level is None and r["level"] > 0 or r["level"] == level)]
        return (np.array([sid[r["stem"]] for r in rr]),) + tuple(np.array([r[k] for r in rr]) for k in ("tp", "fp", "fn", "loc_tp"))

    def fmt(d):
        return f"{d['mean']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]"

    out, md = [], []
    for cond in [a.main] + a.also:
        md.append(f"\n### {cond} vs {a.base}\n")
        md.append("| Occlusion | " + " | ".join(["P base", "P recon", "R base", "R recon", "R gain (pts)", "F1 base", "F1 recon",
                                                  "F1 gain (pts)", "loc. recall base", "loc. recall recon", "cls acc base", "cls acc recon"]) + " |")
        md.append("|" + "---|" * 13)
        for L in levels + [None]:
            g0, *b = arr(a.base, L); g1, *c = arr(cond, L)
            assert (g0 == g1).all(), "photo order differs between conditions"
            rb = U.boot_prf(g0, *b, rng, R=a.R); rc = U.boot_prf(g1, *c, rng, R=a.R, other=tuple(b))
            d = rc["diff"]
            loc = lambda x: x[4].sum() / max(1, x[1].sum() + x[3].sum())      # x = (groups, tp, fp, fn, loc_tp): loc_tp / (tp+fn)
            acc = lambda x: x[1].sum() / max(1, x[4].sum())                   # tp / loc_tp
            name = "all (10-80)" if L is None else f"{L}%"
            rec = dict(condition=cond, level=name, P_base=rb["precision"]["mean"], P_recon=rc["precision"]["mean"],
                       R_base=rb["recall"]["mean"], R_recon=rc["recall"]["mean"], R_gain=d["recall"]["mean"], R_gain_lo=d["recall"]["lo"], R_gain_hi=d["recall"]["hi"],
                       F1_base=rb["f1"]["mean"], F1_recon=rc["f1"]["mean"], F1_gain=d["f1"]["mean"], F1_gain_lo=d["f1"]["lo"], F1_gain_hi=d["f1"]["hi"],
                       loc_R_base=loc((g0, *b)), loc_R_recon=loc((g1, *c)), cls_acc_base=acc((g0, *b)), cls_acc_recon=acc((g1, *c)))
            out.append(rec)
            md.append(f"| {name} | {rec['P_base']:.3f} | {rec['P_recon']:.3f} | {rec['R_base']:.3f} | {rec['R_recon']:.3f} | "
                      f"{100 * d['recall']['mean']:+.1f} [{100 * d['recall']['lo']:+.1f},{100 * d['recall']['hi']:+.1f}] | "
                      f"{rec['F1_base']:.3f} | {rec['F1_recon']:.3f} | "
                      f"{100 * d['f1']['mean']:+.1f} [{100 * d['f1']['lo']:+.1f},{100 * d['f1']['hi']:+.1f}] | "
                      f"{rec['loc_R_base']:.3f} | {rec['loc_R_recon']:.3f} | {rec['cls_acc_base']:.3f} | {rec['cls_acc_recon']:.3f} |")
    stem_out = os.path.splitext(a.csv)[0].replace("per_record", "level_table")
    with open(stem_out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    open(stem_out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md)); print(f"\nsaved {stem_out}.csv and {stem_out}.md")


if __name__ == "__main__":
    main()
