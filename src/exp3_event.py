#!/usr/bin/env python3
"""LUCID 第二轮实验 · D组：事件级溯源 + 可解释性 + 证据必要性

问题：
  Q10 把逐条告警"拼成事件"能做到什么程度？窗口多大会碎片化、多大又过度合并？
  Q11 结论是否真的依赖证据？（删掉关键日志行，结论会不会塌）
  Q12 变量归一化（不改变语义）后，事件判定是否稳定？

输出：results2/q10_event_metrics.csv, q10_gap_sweep.csv, q11_evidence.csv, q12_stability.csv, 图
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RES = C.RES2
FIG = RES / "figures"


def stitch(ts, flagged, key, gap_min):
    """按实体 + 时间邻近把告警行聚成事件"""
    clusters, cur, last_t, last_key = [], [], None, None
    for i in np.where(flagged)[0]:
        k, t = key[i], ts[i]
        if cur and k == last_key and (t - last_t) <= gap_min * 60:
            cur.append(i)
        else:
            if cur:
                clusters.append(cur)
            cur = [i]
        last_key, last_t = k, t
    if cur:
        clusters.append(cur)
    return clusters


def main():
    df, feats = C.load_data()
    n = len(df)
    cut = int(n * 0.7)
    y = df["y"].values
    eid = df["event_id"].fillna("").values
    ts = df["ts"].astype("int64").values / 1e9
    key = df["host"].values
    raw = df["raw"].values

    # 检测器：同源最优的文本表示模型
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=40000, min_df=2)
    A = vec.fit_transform(raw[:cut])
    model = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
    model.fit(A, y[:cut])
    score = model.predict_proba(vec.transform(raw[cut:]))[:, 1]

    prec, rec, thrs = precision_recall_curve(y[cut:], score)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    thr = float(thrs[int(np.argmax(f1s))])
    print(f"检测器 PR-AUC={average_precision_score(y[cut:], score):.3f}，工作阈值 {thr:.2f}")

    ys, ts_s, keys, eids = y[cut:], ts[cut:], key[cut:], eid[cut:]
    flagged = score >= thr
    gt_events = sorted({e for e in eids if e})
    print(f"测试段真事件 {len(gt_events)} 个，检出行 {flagged.sum()} / {len(ys)}")

    # ---------- Q10 窗口扫描 ----------
    rows = []
    for gap in [2, 5, 15, 30, 60, 120]:
        cl = stitch(ts_s, flagged, keys, gap)
        covered = {e for i in np.where(flagged)[0] for e in [eids[i]] if e}
        recall = len(covered) / len(gt_events)
        purities, frag, over = [], [], []
        for c in cl:
            ids = [eids[i] for i in c if eids[i]]
            if not ids:
                continue
            dom = max(set(ids), key=ids.count)
            purities.append(ids.count(dom) / len(c))
            over.append(len(set(ids)))
        for e in gt_events:
            frag.append(sum(1 for c in cl if any(eids[i] == e for i in c)))
        rows.append(dict(gap_min=gap, n_clusters=len(cl), event_recall=recall,
                         mean_purity=float(np.mean(purities)) if purities else 0.0,
                         mean_fragmentation=float(np.mean(frag)) if frag else 0.0,
                         max_over_merge=int(np.max(over)) if over else 0,
                         mean_over_merge=float(np.mean(over)) if over else 0.0))
        print(f"  窗口 {gap:>3} 分钟：簇 {len(cl):>3} 个，事件召回 {recall:.3f}，"
              f"纯度 {rows[-1]['mean_purity']:.3f}，碎片 {rows[-1]['mean_fragmentation']:.2f}，"
              f"单簇最多含 {rows[-1]['max_over_merge']} 个真事件")
    gdf = pd.DataFrame(rows)
    gdf.to_csv(RES / "q10_gap_sweep.csv", index=False)

    # 选综合最优（纯度 × 召回 / 碎片惩罚）
    gdf["score"] = gdf.event_recall * gdf.mean_purity / gdf.mean_fragmentation.clip(lower=1)
    best_gap = int(gdf.sort_values("score", ascending=False).iloc[0].gap_min)
    print(f"\nQ10 综合最优窗口：{best_gap} 分钟")
    cl = stitch(ts_s, flagged, keys, best_gap)
    pur = []
    for c in cl:
        ids = [eids[i] for i in c if eids[i]]
        if ids:
            pur.append(ids.count(max(set(ids), key=ids.count)) / len(c))
    ev_recall = len({e for i in np.where(flagged)[0] for e in [eids[i]] if e}) / len(gt_events)
    pd.DataFrame([dict(gap_min=best_gap, n_clusters=len(cl), event_recall=ev_recall,
                       mean_purity=float(np.mean(pur)) if pur else 0.0)]).to_csv(
        RES / "q10_event_metrics.csv", index=False)

    # ---------- Q11 证据必要性 ----------
    rows = []
    for k in [1, 3, 5, 10]:
        collapsed = 0
        n_ev = 0
        for c in cl:
            ids = [eids[i] for i in c if eids[i] and ys[i] == 1]
            if not ids:
                continue
            n_ev += 1
            order = sorted(c, key=lambda i: -score[i])
            rest = order[k:]
            if not rest or max(score[i] for i in rest) < thr:
                collapsed += 1
        rows.append(dict(remove_top_k=k, n_events=n_ev, collapsed_ratio=collapsed / max(n_ev, 1)))
        print(f"  删掉最高分的 {k:>2} 行后，事件整体跌破阈值的比例：{rows[-1]['collapsed_ratio']:.3f}"
              f"（{collapsed}/{n_ev}）")
    edf = pd.DataFrame(rows)
    edf.to_csv(RES / "q11_evidence.csv", index=False)

    # ---------- Q12 归一化后稳定性 ----------
    import re
    RE_IPX = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")

    def norm(s):
        s = RE_IPX.sub("<IP>", s)
        s = re.sub(r"port \d{4,5}", "port <PORT>", s)
        s = re.sub(r'"dport":\d+', '"dport":<PORT>', s)
        s = re.sub(r'"bytes_(out|in)":\d+', r'"bytes_\1":<N>', s)
        s = re.sub(r"\[\d{2,6}\]", "[<PID>]", s)
        s = re.sub(r"\bsession \d+", "session <N>", s)
        s = re.sub(r"\b\d{6,}\b", "<N>", s)
        return s

    raw_n = [norm(s) for s in raw]
    vec2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=40000, min_df=2)
    An = vec2.fit_transform(raw_n[:cut])
    mn = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
    mn.fit(An, y[:cut])
    score_n = mn.predict_proba(vec2.transform(raw_n[cut:]))[:, 1]
    prec2, rec2, thrs2 = precision_recall_curve(y[cut:], score_n)
    f1s2 = 2 * prec2 * rec2 / np.maximum(prec2 + rec2, 1e-9)
    thr_n = float(thrs2[int(np.argmax(f1s2))])
    flag_n = score_n >= thr_n

    inter = (flagged & flag_n).sum()
    union = (flagged | flag_n).sum()
    jacc = inter / max(union, 1)
    cl_n = stitch(ts_s, flag_n, keys, best_gap)
    cov_n = {e for i in np.where(flag_n)[0] for e in [eids[i]] if e}
    stab = pd.DataFrame([
        dict(condition="原始", pr_auc=average_precision_score(y[cut:], score), thr=thr,
             flagged=int(flagged.sum()), events=len(cl), event_recall=len({e for i in np.where(flagged)[0]
                                                                          for e in [eids[i]] if e}) / len(gt_events)),
        dict(condition="变量归一化", pr_auc=average_precision_score(y[cut:], score_n), thr=thr_n,
             flagged=int(flag_n.sum()), events=len(cl_n), event_recall=len(cov_n) / len(gt_events)),
    ])
    stab["flag_jaccard"] = [1.0, jacc]
    stab.to_csv(RES / "q12_stability.csv", index=False)
    print(f"\nQ12 归一化前后：检出集合 Jaccard={jacc:.3f}，"
          f"事件数 {len(cl)}→{len(cl_n)}，事件召回 {stab.event_recall.iloc[0]:.3f}→{stab.event_recall.iloc[1]:.3f}")

    # ---------- 图 ----------
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(gdf.gap_min, gdf.mean_fragmentation, "o-", label="fragmentation (clusters per event)")
    ax.plot(gdf.gap_min, gdf.max_over_merge, "s-", label="max over-merge (events per cluster)")
    ax.plot(gdf.gap_min, gdf.mean_purity, "^-", label="purity")
    ax.set_xlabel("stitching window (minutes)")
    ax.set_title("Event stitching: fragmentation vs over-merging")
    ax.legend(fontsize=9); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "stitching.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(edf.remove_top_k, edf.collapsed_ratio, "o-")
    ax.set_xlabel("evidence lines removed (top-scored)")
    ax.set_ylabel("share of events collapsing below threshold")
    ax.set_title("Evidence necessity (counterfactual deletion)")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "evidence.png", dpi=160); plt.close(fig)

    print(f"\n结果写入 {RES}")


if __name__ == "__main__":
    main()
