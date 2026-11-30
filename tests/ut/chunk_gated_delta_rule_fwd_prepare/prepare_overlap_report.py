"""Prepare 重叠归因报告：pack 级窗口 + AIV_S3 子段 + 四分重算。

输入是 parse_timer_csv.py 产出的 rank_0_npu_time_parsed.csv（每核一行，宽表）。
输出：

  pack_timeline_<tag>.csv     每行一个 (物理核, pack) 的 AIV/AIC 窗口
  stage_breakdown_<tag>.csv   每行一个 (核, task) 的 AIV_S3 五个子段
  overlap_summary_<tag>.md    四分重算、pack 间隙、子段占比、判定表

用法：
  python prepare_overlap_report.py --parsed out/p_c0/rank_0_npu_time_parsed.csv \
      --tag c0 --cycles-per-us 1003.5 --msprof 142.8 255.3 36.5 173.2
"""

import argparse
import csv
import statistics
from pathlib import Path

# 这些是等待/窗口，不是忙时，不进四分
NOT_BUSY = ("KERNEL_TIMING", "AIV_PACK", "AIC_PACK")
NOT_BUSY_KEY = ("WAIT",)

S3_SUB = ("AIV_S3_KKT_MUL", "AIV_S3_PACK", "AIV_S3_NEGL_L1",
          "AIV_S3_VCS", "AIV_S3_LEAF_UP")


def is_busy(name):
    if name in NOT_BUSY:
        return False
    return not any(k in name for k in NOT_BUSY_KEY)


def split_stage_key(key):
    """'AIV_S3_VCS_12' -> ('AIV_S3_VCS', 12)"""
    head, _, tail = key.rpartition("_")
    if head and tail.isdigit():
        return head, int(tail)
    return key, None


def load_parsed(path):
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, rows


def index_columns(header):
    """name -> (start_col, end_col)"""
    cols = {}
    for i, name in enumerate(header):
        if name.endswith("_start_cycle"):
            key = name[: -len("_start_cycle")]
            cols[key] = (i, header.index(f"{key}_end_cycle"))
    return cols


def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def length(intervals):
    return sum(e - s for s, e in intervals)


def intersect(a, b):
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def clip(intervals, lo, hi):
    out = []
    for s, e in intervals:
        s2, e2 = max(s, lo), min(e, hi)
        if e2 > s2:
            out.append((s2, e2))
    return out


def collect(row, cols, want):
    """want(stage_name, iter) -> bool；返回 [(s, e)] 与 [(stage, iter, s, e)]"""
    flat, tagged = [], []
    for key, (cs, ce) in cols.items():
        name, it = split_stage_key(key)
        if not want(name, it):
            continue
        s = int(row[cs])
        e = int(row[ce])
        if s <= 0 or e <= s:
            continue
        flat.append((s, e))
        tagged.append((name, it, s, e))
    return flat, tagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed", required=True)
    ap.add_argument("--tag", default="case")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cycles-per-us", type=float, default=1003.5)
    ap.add_argument("--msprof", type=float, nargs=4, default=None,
                    metavar=("BOTH", "AIV_ONLY", "AIC_ONLY", "IDLE"),
                    help="msprof 实测四分，用于验收（±5%%）")
    args = ap.parse_args()

    parsed = Path(args.parsed)
    out_dir = Path(args.out_dir) if args.out_dir else parsed.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cyc2us = lambda c: c / args.cycles_per_us  # noqa: E731

    header, rows = load_parsed(parsed)
    cols = index_columns(header)
    if not cols:
        raise SystemExit(f"no stage columns in {parsed}")

    # core_id -> row dict；group = core_id // 3，0=AIC 1=AIV0 2=AIV1
    per_core = {}
    for row in rows:
        core_id = int(row[0])
        per_core[core_id] = row

    groups = sorted({cid // 3 for cid in per_core})

    # ---------- 1. pack 时间线 ----------
    timeline = []
    four = {"both": 0, "aiv": 0, "aic": 0, "idle": 0}
    for g in groups:
        aic_row = per_core.get(g * 3)
        aiv_rows = [per_core.get(g * 3 + k) for k in (1, 2)]
        aiv_rows = [r for r in aiv_rows if r is not None]
        if aic_row is None or not aiv_rows:
            continue

        aic_win = {it: (s, e) for name, it, s, e in
                   collect(aic_row, cols, lambda n, i: n == "AIC_PACK")[1]}
        aiv_win = {}
        for r in aiv_rows:
            for name, it, s, e in collect(r, cols, lambda n, i: n == "AIV_PACK")[1]:
                if it in aiv_win:
                    lo = min(aiv_win[it][0], s)
                    hi = max(aiv_win[it][1], e)
                    aiv_win[it] = (lo, hi)
                else:
                    aiv_win[it] = (s, e)

        aic_busy = merge(collect(aic_row, cols, lambda n, i: is_busy(n))[0])
        aiv_busy = merge([iv for r in aiv_rows
                          for iv in collect(r, cols, lambda n, i: is_busy(n))[0]])

        prev_aiv_end = None
        for it in sorted(set(aic_win) | set(aiv_win)):
            aw = aiv_win.get(it)
            cw = aic_win.get(it)
            if aw is None or cw is None:
                continue
            lo = min(aw[0], cw[0])
            hi = max(aw[1], cw[1])
            A = merge(clip(aiv_busy, lo, hi))
            B = merge(clip(aic_busy, lo, hi))
            both = length(intersect(A, B))
            four["both"] += both
            four["aiv"] += length(A) - both
            four["aic"] += length(B) - both
            four["idle"] += (hi - lo) - length(merge(A + B))
            timeline.append({
                "group": g,
                "pack_seq": it,
                "aiv_start": aw[0], "aiv_end": aw[1],
                "aic_start": cw[0], "aic_end": cw[1],
                "pack_wall_aiv": aw[1] - aw[0],
                "pack_wall_aic": cw[1] - cw[0],
                "pack_gap": (aw[0] - prev_aiv_end) if prev_aiv_end is not None else 0,
                "cross_skew": abs(aw[1] - cw[1]),
            })
            prev_aiv_end = aw[1]

    tl_path = out_dir / f"pack_timeline_{args.tag}.csv"
    with open(tl_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(timeline[0].keys()) if timeline else
                           ["group", "pack_seq"])
        w.writeheader()
        w.writerows(timeline)

    # ---------- 2. AIV_S3 子段 ----------
    breakdown = []
    for cid in sorted(per_core):
        row = per_core[cid]
        if cid % 3 == 0:
            continue
        total = {it: (s, e) for name, it, s, e in
                 collect(row, cols, lambda n, i: n == "AIV_S3")[1]}
        for name, it, s, e in collect(row, cols, lambda n, i: n in S3_SUB)[1]:
            base = total.get(it)
            breakdown.append({
                "core_id": cid,
                "sub_id": cid % 3 - 1,
                "task_iter": it,
                "stage": name,
                "dur_cyc": e - s,
                "dur_us": round(cyc2us(e - s), 3),
                "share_of_s3": round((e - s) / (base[1] - base[0]), 4) if base and base[1] > base[0] else "",
            })

    bd_path = out_dir / f"stage_breakdown_{args.tag}.csv"
    with open(bd_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["core_id", "sub_id", "task_iter", "stage",
                                          "dur_cyc", "dur_us", "share_of_s3"])
        w.writeheader()
        w.writerows(breakdown)

    # ---------- 3. 汇总 ----------
    s3_self = {}
    for cid in sorted(per_core):
        row = per_core[cid]
        if cid % 3 == 0:
            continue
        for name, it, s, e in collect(row, cols, lambda n, i: n == "AIV_S3")[1]:
            s3_self.setdefault("AIV_S3", []).append(e - s)
    sub_tot = {}
    for b in breakdown:
        sub_tot.setdefault(b["stage"], []).append(b["dur_cyc"])

    lines = [f"# Prepare 重叠归因 · {args.tag}", ""]
    lines += ["## 1 四分重算（含 prologue/epilogue，与 msprof 同口径需同窗口）", "",
              "| 项 | 本报告 µs | 占比 | msprof µs | 偏差 |", "| --- | ---: | ---: | ---: | ---: |"]
    tot = sum(four.values()) or 1
    labels = [("both", "都忙"), ("aiv", "只 AIV 忙"), ("aic", "只 AIC 忙"), ("idle", "都空")]
    for i, (k, lab) in enumerate(labels):
        ref = args.msprof[i] if args.msprof else None
        dev = f"{(cyc2us(four[k]) - ref) / ref * 100:+.1f}%" if ref else "-"
        lines.append(f"| {lab} | {cyc2us(four[k]):.1f} | {four[k] / tot * 100:.1f}% | "
                     f"{ref if ref else '-'} | {dev} |")
    lines.append("")

    if timeline:
        gaps = [t["pack_gap"] for t in timeline if t["pack_seq"] > 0]
        walls = [t["pack_wall_aiv"] for t in timeline]
        skews = [t["cross_skew"] for t in timeline]
        packs_per_core = len({(t["group"], t["pack_seq"]) for t in timeline}) / max(1, len(groups))
        lines += ["## 2 pack 级窗口", "",
                  f"- pack 窗口数：{len(timeline)}（每物理核 {packs_per_core:.1f} 个）",
                  f"- pack_wall_aiv 中位数 {cyc2us(statistics.median(walls)):.1f} µs，"
                  f"max {cyc2us(max(walls)):.1f} µs",
                  f"- pack_gap 中位数 {cyc2us(statistics.median(gaps)) if gaps else 0:.1f} µs，"
                  f"合计 {cyc2us(sum(gaps)):.1f} µs",
                  f"- cross_skew 中位数 {cyc2us(statistics.median(skews)):.1f} µs，"
                  f"p90 {cyc2us(sorted(skews)[int(len(skews) * 0.9)]):.1f} µs",
                  ""]
        idle_total = four["idle"]
        gap_total = sum(gaps)
        lines += [f"- pack 间隙 / 都空 = {gap_total / idle_total * 100:.1f}%"
                  if idle_total else "-", ""]

    lines += ["## 3 AIV_S3 子段", "",
              "| 子段 | 中位数 µs | 合计 µs | 占 AIV_S3 |", "| --- | ---: | ---: | ---: |"]
    s3_med = statistics.median(s3_self.get("AIV_S3", [0])) if s3_self.get("AIV_S3") else 0
    for name in S3_SUB:
        v = sub_tot.get(name, [])
        if not v:
            lines.append(f"| {name} | - | - | - |")
            continue
        med = statistics.median(v)
        lines.append(f"| {name} | {cyc2us(med):.2f} | {cyc2us(sum(v)):.1f} | "
                     f"{med / s3_med * 100:.1f}% |")
    lines.append(f"| **AIV_S3 全体** | {cyc2us(s3_med):.2f} | "
                 f"{cyc2us(sum(s3_self.get('AIV_S3', []))):.1f} | 100% |")
    lines.append("")

    vcs = sub_tot.get("AIV_S3_VCS", [])
    if vcs and s3_med:
        share = statistics.median(vcs) / s3_med * 100
        lines += [f"**VCS 占 AIV_S3 中位数 {share:.1f}%** → "
                  + ("≥55%，VCS 是 AIV 关键路径主体，迁 cube 优先级最高"
                     if share >= 55 else "<55%，VCS 不是主体，先看别的子段"), ""]

    md_path = out_dir / f"overlap_summary_{args.tag}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[INFO] 写出：{tl_path}\n[INFO] 写出：{bd_path}\n[INFO] 写出：{md_path}")


if __name__ == "__main__":
    main()
