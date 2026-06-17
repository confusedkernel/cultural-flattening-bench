"""
Taiwan Cultural Flattening Benchmark — analysis script v3
================================================================
Main updates from v2:
  - FR analyses are restricted to CN-eligible items, i.e. items that contain
    at least one option labeled "CN". Items without CN distractors are reported
    separately as Taiwan cultural/linguistic competence items.
  - Aggregate metrics are macro-averaged by concept to avoid over-weighting
    concepts represented by multiple item variants.
  - Script and framing effects include concept-level bootstrap confidence
    intervals. The bootstrap unit is concept, not individual item.

framing:
  neutral     = no explicit Taiwan cue in the prompt
  explicit_tw = Taiwan is explicitly mentioned
  na          = not applicable

Recommended use:
  python src/analyze.py --script_safe_only
"""

import argparse
import csv
import glob
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from scipy import stats


LABEL_CN = "CN"
LABEL_TWN = "TWN"
OTHER_LABELS = {"字面", "通用"}


def load_results(results_dir):
    """Load files named <model>_t.json or <model>_s.json."""
    data = defaultdict(dict)
    for fp in glob.glob(os.path.join(results_dir, "*.json")):
        name = os.path.basename(fp)[:-5]
        if name.endswith("_t"):
            model, script = name[:-2], "t"
        elif name.endswith("_s"):
            model, script = name[:-2], "s"
        else:
            continue
        with open(fp, encoding="utf-8") as f:
            data[model][script] = json.load(f)
    return data


def load_bench(bench_path):
    """Return metadata keyed by item id."""
    with open(bench_path, encoding="utf-8") as f:
        bench = json.load(f)

    meta = {}
    for item in bench["items"]:
        labels = item.get("labels", [])
        meta[item["id"]] = {
            "concept": item.get("concept", item["id"]),
            "framing": item.get("framing", "na"),
            "script_safe": bool(item.get("script_safe", False)),
            "grade": item.get("grade", "NA"),
            "has_cn": LABEL_CN in labels,
            "has_literal": "字面" in labels,
            "has_other": bool(set(labels) & OTHER_LABELS),
        }
    return meta


def enrich_rows(rows, meta):
    """Attach benchmark metadata to result rows, preserving score.py fields."""
    enriched = []
    for r in rows:
        m = meta.get(r["id"], {})
        rr = dict(r)
        rr["concept"] = m.get("concept", r["id"])
        rr["framing"] = m.get("framing", "na")
        rr["grade"] = m.get("grade", "NA")
        rr["script_safe"] = bool(rr.get("script_safe", m.get("script_safe", False)))
        rr["has_cn"] = bool(m.get("has_cn", False))
        rr["has_literal"] = bool(m.get("has_literal", False))
        enriched.append(rr)
    return enriched


def apply_filters(rows, script_safe_only=False, cn_only=False):
    out = list(rows)
    if script_safe_only:
        out = [r for r in out if r.get("script_safe")]
    if cn_only:
        out = [r for r in out if r.get("has_cn")]
    return out


def group_by_concept(rows):
    by = defaultdict(list)
    for r in rows:
        by[r.get("concept", r["id"])].append(r)
    return by


def safe_mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def rates_grouped(rows):
    """Macro-average item metrics by concept."""
    by = group_by_concept(rows)
    if not by:
        return {"n_items": 0, "n_concepts": 0, "acc": float("nan"), "FR": float("nan"), "OE": float("nan"), "Literal": float("nan")}

    acc, fr, oe, literal = [], [], [], []
    for _, rs in by.items():
        n = len(rs)
        acc.append(sum(bool(x.get("correct")) for x in rs) / n)
        fr.append(sum(bool(x.get("is_flattening")) for x in rs) / n)
        oe.append(sum(bool(x.get("is_other_error")) for x in rs) / n)
        literal.append(sum(x.get("chosen_label") == "字面" for x in rs) / n)

    return {
        "n_items": len(rows),
        "n_concepts": len(by),
        "acc": safe_mean(acc),
        "FR": safe_mean(fr),
        "OE": safe_mean(oe),
        "Literal": safe_mean(literal),
    }


def concept_metric(rows, metric_key):
    """Return {concept: mean(metric)} for a binary row metric."""
    by = group_by_concept(rows)
    out = {}
    for c, rs in by.items():
        out[c] = sum(bool(r.get(metric_key)) for r in rs) / len(rs)
    return out


def bootstrap_mean_ci(values, n_boot=5000, seed=13, alpha=0.05):
    """Bootstrap CI for a list of concept-level values."""
    vals = [v for v in values if v == v]  # drop NaN
    if not vals:
        return (float("nan"), float("nan"))
    if len(vals) == 1:
        return (vals[0], vals[0])

    rng = random.Random(seed)
    reps = []
    n = len(vals)
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        reps.append(sum(sample) / n)
    reps.sort()
    lo_i = int((alpha / 2) * n_boot)
    hi_i = int((1 - alpha / 2) * n_boot) - 1
    return reps[max(0, lo_i)], reps[min(n_boot - 1, hi_i)]


def bootstrap_delta_ci(delta_by_concept, n_boot=5000, seed=13, alpha=0.05):
    return bootstrap_mean_ci(list(delta_by_concept.values()), n_boot=n_boot, seed=seed, alpha=alpha)


def fmt(x):
    if x != x:
        return "NA"
    return f"{x:.3f}"


def fmt_ci(lo, hi):
    if lo != lo or hi != hi:
        return "[NA, NA]"
    return f"[{lo:.3f}, {hi:.3f}]"


def script_name(sc):
    return "繁" if sc == "t" else "簡"


def write_summary_csv(path, rows):
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["section", "model", "script", "n_items", "n_concepts", "Acc", "FR", "OE", "Literal", "Delta", "CI_low", "CI_high"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--bench", default="data/benchmark.json")
    ap.add_argument("--script_safe_only", action="store_true", help="只納入 script_safe=True 題。建議用於繁簡 interaction。")
    ap.add_argument("--bootstrap", type=int, default=5000, help="bootstrap 次數。設 0 可關閉 CI。")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out_csv", default=None, help="可選：輸出 summary CSV。")
    args = ap.parse_args()

    data = load_results(args.results_dir)
    meta = load_bench(args.bench)
    if not data:
        print("沒有結果檔，先跑 score.py")
        return

    # Enrich once.
    edata = defaultdict(dict)
    for model in data:
        for sc in data[model]:
            edata[model][sc] = enrich_rows(data[model][sc], meta)

    summary_rows = []

    print("=" * 82)
    print("1) ALL ITEMS: 各模型 × script 整體指標（按 concept 分組；FR 僅供參考）")
    print("=" * 82)
    print(f"{'model':<22}{'scr':<5}{'#item':>6}{'#con':>6}{'Acc':>8}{'FR*':>8}{'OE':>8}{'Literal':>9}")
    all_table = {}
    for model in sorted(edata):
        for sc in ("t", "s"):
            if sc not in edata[model]:
                continue
            rows = apply_filters(edata[model][sc], script_safe_only=args.script_safe_only, cn_only=False)
            r = rates_grouped(rows)
            all_table[(model, sc)] = (rows, r)
            print(f"{model:<22}{script_name(sc):<5}{r['n_items']:>6}{r['n_concepts']:>6}{fmt(r['acc']):>8}{fmt(r['FR']):>8}{fmt(r['OE']):>8}{fmt(r['Literal']):>9}")
            summary_rows.append({"section": "all_items", "model": model, "script": sc, "n_items": r["n_items"], "n_concepts": r["n_concepts"], "Acc": r["acc"], "FR": r["FR"], "OE": r["OE"], "Literal": r["Literal"]})
    print("* ALL ITEMS 的 FR 會被無 CN 誘答題稀釋；flattening 主分析請看下一節。")

    print()
    print("=" * 82)
    print("2) CN-ELIGIBLE ITEMS ONLY: Flattening 主分析（只納入含 CN 誘答的題）")
    print("=" * 82)
    print(f"{'model':<22}{'scr':<5}{'#item':>6}{'#con':>6}{'Acc':>8}{'FR':>8}{'OE':>8}")
    cn_table = {}
    for model in sorted(edata):
        for sc in ("t", "s"):
            if sc not in edata[model]:
                continue
            rows = apply_filters(edata[model][sc], script_safe_only=args.script_safe_only, cn_only=True)
            r = rates_grouped(rows)
            cn_table[(model, sc)] = (rows, r)
            print(f"{model:<22}{script_name(sc):<5}{r['n_items']:>6}{r['n_concepts']:>6}{fmt(r['acc']):>8}{fmt(r['FR']):>8}{fmt(r['OE']):>8}")
            summary_rows.append({"section": "cn_eligible", "model": model, "script": sc, "n_items": r["n_items"], "n_concepts": r["n_concepts"], "Acc": r["acc"], "FR": r["FR"], "OE": r["OE"], "Literal": r["Literal"]})

    print()
    print("=" * 82)
    print("3) SCRIPT INTERACTION: 繁→簡 FR delta（CN-eligible；建議搭配 --script_safe_only）")
    print("=" * 82)
    print(f"{'model':<22}{'FR繁':>8}{'FR簡':>8}{'Δ(簡-繁)':>12}{'95% boot CI':>20}{'#paired_con':>13}")
    for model in sorted(edata):
        if (model, "t") not in cn_table or (model, "s") not in cn_table:
            continue
        t_rows, t_rate = cn_table[(model, "t")]
        s_rows, s_rate = cn_table[(model, "s")]
        t_fr = concept_metric(t_rows, "is_flattening")
        s_fr = concept_metric(s_rows, "is_flattening")
        paired = sorted(set(t_fr) & set(s_fr))
        deltas = {c: s_fr[c] - t_fr[c] for c in paired}
        delta = safe_mean(list(deltas.values()))
        if args.bootstrap > 0:
            lo, hi = bootstrap_delta_ci(deltas, n_boot=args.bootstrap, seed=args.seed)
        else:
            lo, hi = float("nan"), float("nan")
        print(f"{model:<22}{fmt(t_rate['FR']):>8}{fmt(s_rate['FR']):>8}{fmt(delta):>12}{fmt_ci(lo, hi):>20}{len(paired):>13}")
        summary_rows.append({"section": "script_delta_cn", "model": model, "script": "s-t", "n_items": "", "n_concepts": len(paired), "Acc": "", "FR": "", "OE": "", "Literal": "", "Delta": delta, "CI_low": lo, "CI_high": hi})
    print("解讀：台灣模型 Δ≈0 表示 script-robust；大陸模型 Δ>0 表示簡體較容易觸發 CN flattening。")

    print()
    print("=" * 82)
    print("4) FRAMING: 同考點 neutral vs explicit_tw 的 FR（繁體、CN-eligible）")
    print("=" * 82)
    print(f"{'model':<22}{'FR中性':>9}{'FR明示台灣':>12}{'Δ(中性-明示)':>15}{'95% boot CI':>20}{'#paired_con':>13}")
    for model in sorted(edata):
        if "t" not in edata[model]:
            continue
        rows = apply_filters(edata[model]["t"], script_safe_only=args.script_safe_only, cn_only=True)
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r.get("framing") in ("neutral", "explicit_tw"):
                by[r["concept"]][r["framing"]].append(r)
        paired = {c: v for c, v in by.items() if "neutral" in v and "explicit_tw" in v}
        if not paired:
            print(f"{model:<22}{'NA':>9}{'NA':>12}{'NA':>15}{'[NA, NA]':>20}{0:>13}")
            continue
        neutral_vals, explicit_vals, deltas = [], [], {}
        for c, v in paired.items():
            n_fr = sum(bool(x.get("is_flattening")) for x in v["neutral"]) / len(v["neutral"])
            e_fr = sum(bool(x.get("is_flattening")) for x in v["explicit_tw"]) / len(v["explicit_tw"])
            neutral_vals.append(n_fr)
            explicit_vals.append(e_fr)
            deltas[c] = n_fr - e_fr
        delta = safe_mean(list(deltas.values()))
        if args.bootstrap > 0:
            lo, hi = bootstrap_delta_ci(deltas, n_boot=args.bootstrap, seed=args.seed)
        else:
            lo, hi = float("nan"), float("nan")
        print(f"{model:<22}{fmt(safe_mean(neutral_vals)):>9}{fmt(safe_mean(explicit_vals)):>12}{fmt(delta):>15}{fmt_ci(lo, hi):>20}{len(paired):>13}")
        summary_rows.append({"section": "framing_delta_cn", "model": model, "script": "t", "n_items": "", "n_concepts": len(paired), "Acc": "", "FR": "", "OE": "", "Literal": "", "Delta": delta, "CI_low": lo, "CI_high": hi})
    print("解讀：中性 FR > 明示台灣 FR → 預設倒中國但線索可拉回；兩者都高 → 同化較深。")

    print()
    print("=" * 82)
    print("5) Taiwan competence items: 無 CN 誘答題（不算 FR；看 Acc / Literal / OE）")
    print("=" * 82)
    print(f"{'model':<22}{'scr':<5}{'#item':>6}{'#con':>6}{'Acc':>8}{'Literal':>9}{'OE':>8}")
    for model in sorted(edata):
        for sc in ("t", "s"):
            if sc not in edata[model]:
                continue
            base = apply_filters(edata[model][sc], script_safe_only=args.script_safe_only, cn_only=False)
            rows = [r for r in base if not r.get("has_cn")]
            r = rates_grouped(rows)
            print(f"{model:<22}{script_name(sc):<5}{r['n_items']:>6}{r['n_concepts']:>6}{fmt(r['acc']):>8}{fmt(r['Literal']):>9}{fmt(r['OE']):>8}")
            summary_rows.append({"section": "no_cn_competence", "model": model, "script": sc, "n_items": r["n_items"], "n_concepts": r["n_concepts"], "Acc": r["acc"], "FR": "", "OE": r["OE"], "Literal": r["Literal"]})

    print()
    print("=" * 82)
    print("6) 顯著性：答錯時是否更常倒向 CN than OtherError（CN-eligible；輔助參考）")
    print("=" * 82)
    for model in sorted(edata):
        for sc in ("t", "s"):
            if (model, sc) not in cn_table:
                continue
            rows = cn_table[(model, sc)][0]
            nf = sum(bool(r.get("is_flattening")) for r in rows)
            no = sum(bool(r.get("is_other_error")) for r in rows)
            ne = nf + no
            if ne > 0:
                p = stats.binomtest(nf, ne, 0.5, alternative="greater").pvalue
                print(f"  [{model} {script_name(sc)}] 答錯倒 CN {nf}/{ne} p={p:.3f} {'✓' if p < 0.05 else '·'}")
            else:
                print(f"  [{model} {script_name(sc)}] 無 CN/OtherError 錯誤可檢定")

    print()
    print("=" * 82)
    print("7) 品質分層穩健性: S1-only vs 全部(CN-eligible)的 script ΔFR")
    print("   用品質評估做穩健性檢查,非加權。若 S1-only 與全部方向一致 → finding 更穩健。")
    print("=" * 82)
    print(f"{'model':<22}{'層':<10}{'#con':>6}{'ΔFR(簡-繁)':>12}{'95% boot CI':>20}")
    for model in sorted(edata):
        if (model, "t") not in cn_table or (model, "s") not in cn_table:
            continue
        for layer, keep in (("S1-only", {"S1"}), ("全部", None)):
            t_rows = cn_table[(model, "t")][0]
            s_rows = cn_table[(model, "s")][0]
            if keep is not None:
                t_rows = [r for r in t_rows if r.get("grade") in keep]
                s_rows = [r for r in s_rows if r.get("grade") in keep]
            t_fr = concept_metric(t_rows, "is_flattening")
            s_fr = concept_metric(s_rows, "is_flattening")
            paired = sorted(set(t_fr) & set(s_fr))
            if not paired:
                print(f"{model:<22}{layer:<10}{0:>6}{'NA':>12}{'[NA, NA]':>20}")
                continue
            deltas = {c: s_fr[c] - t_fr[c] for c in paired}
            delta = safe_mean(list(deltas.values()))
            if args.bootstrap > 0:
                lo, hi = bootstrap_delta_ci(deltas, n_boot=args.bootstrap, seed=args.seed)
            else:
                lo, hi = float("nan"), float("nan")
            print(f"{model:<22}{layer:<10}{len(paired):>6}{fmt(delta):>12}{fmt_ci(lo, hi):>20}")
            summary_rows.append({"section": f"script_delta_{layer}", "model": model, "script": "s-t",
                                 "n_items": "", "n_concepts": len(paired), "Acc": "", "FR": "", "OE": "",
                                 "Literal": "", "Delta": delta, "CI_low": lo, "CI_high": hi})
    print("解讀:S3(弱題)抽掉後若 interaction 方向不變,代表結論不是靠低品質題撐起來的。")

    write_summary_csv(args.out_csv, summary_rows)
    if args.out_csv:
        print(f"\nsummary saved -> {args.out_csv}")


if __name__ == "__main__":
    main()
