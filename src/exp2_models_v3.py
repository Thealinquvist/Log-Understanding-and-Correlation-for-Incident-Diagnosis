#!/usr/bin/env python3
"""LUCID 第二轮实验 · A组（v3）：模型矩阵 / 消融 / 按类别补位 / 三档分流 / 跨源泛化 / 抗扰动

v3 相对 v2 的方法学修正：
  1) 不平衡任务不再只看 0.5 阈值，统一报告 PR-AUC（阈值无关）+ 最优阈值 F1
  2) 主分数改用 7 类多分类模型的 1-P(正常)（与第一轮一致，且校准更好）
  3) 三档分流改为按"保留音量分位"切分，直接对齐业务口径（保留 X% 找多少）
  4) 归一化后字段解析已健壮化，不再崩溃

输出：results2/*.csv + results2/figures/*.png
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, accuracy_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RES = C.RES2
FIG = RES / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def metrics(y, p, thr=0.5):
    """不平衡检测的标准口径：PR-AUC + 最优阈值 F1 + 0.5 阈值指标"""
    ap = float(average_precision_score(y, p))
    prec, rec, thrs = precision_recall_curve(y, p)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(np.argmax(f1s))
    best_f1 = float(f1s[i])
    best_thr = float(thrs[min(i, len(thrs) - 1)])
    yp = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yp, average="binary", zero_division=0)
    return dict(pr_auc=ap, f1_best=best_f1, thr_best=best_thr,
                accuracy=accuracy_score(y, yp), precision=pr, recall=rc, f1=f1)


def per_class(yc_true, yc_pred):
    p, r, f, s = precision_recall_fscore_support(yc_true, yc_pred, labels=range(len(C.CLASSES)),
                                                 zero_division=0)
    return [dict(cls=C.CLASSES[i], precision=p[i], recall=r[i], f1=f[i], support=int(s[i]))
            for i in range(len(C.CLASSES))]


RE_IPX = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")


def normalize_vars(s):
    """变量归一化：IP / 端口 / PID / 长数字 / 大十六进制 → 占位符"""
    s = RE_IPX.sub("<IP>", s)
    s = re.sub(r"port \d{4,5}", "port <PORT>", s)
    s = re.sub(r'"dport":\d+', '"dport":<PORT>', s)
    s = re.sub(r'"bytes_(out|in)":\d+', r'"bytes_\1":<N>', s)
    s = re.sub(r"\[\d{2,6}\]", "[<PID>]", s)
    s = re.sub(r"session \d+", "session <N>", s)
    s = re.sub(r"\b\d{6,}\b", "<N>", s)
    s = re.sub(r"[0-9a-f]{16,}", "<HEX>", s)
    return s


def main():
    df, feats = C.load_data()
    n = len(df)
    cut = int(n * 0.7)
    tr, te = np.arange(cut), np.arange(cut, n)
    y = df["y"].values
    ycl = df["attack_type"].map(C.CLS2ID).values
    print(f"语料 {n} | 训练 {cut} | 测试 {n-cut} | 测试恶意 {y[te].sum()}\n")

    # ==================== Q1/Q2 模型 × 特征组 ====================
    groups = {"仅文本特征": C.TEXT_FEATS, "仅上下文特征": C.CTX_FEATS,
              "仅结构化字段": C.STRUCT_FEATS, "全量特征": C.ALL_FEATS}
    matrix = {}
    for gname, cols in groups.items():
        Xg = feats[cols].values
        for mname, mk in [
            ("LR", lambda: make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=2000, class_weight="balanced", C=0.5))),
            ("RF", lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                  class_weight="balanced_subsample",
                                                  n_jobs=4, random_state=42)),
            ("LGBM", lambda: lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05,
                                                num_leaves=31, min_child_samples=15,
                                                class_weight="balanced", random_state=42, verbose=-1)),
        ]:
            m = mk()
            m.fit(Xg[tr], y[tr])
            matrix[(gname, mname)] = metrics(y[te], m.predict_proba(Xg[te])[:, 1])
            print(f"  {gname:<12}{mname:<6} PR-AUC={matrix[(gname,mname)]['pr_auc']:.3f} "
                  f"F1*={matrix[(gname,mname)]['f1_best']:.3f}")

    # 多分类口径（全量特征）
    lgb_mc = lgb.LGBMClassifier(objective="multiclass", num_class=len(C.CLASSES),
                                n_estimators=400, learning_rate=0.05, num_leaves=31,
                                min_child_samples=15, class_weight="balanced",
                                random_state=42, verbose=-1)
    X = feats[C.ALL_FEATS].values
    lgb_mc.fit(X[tr], ycl[tr])
    prob = lgb_mc.predict_proba(X[te])
    p_mal = 1 - prob[:, 0]
    pred_cls = lgb_mc.predict(X[te])
    matrix[("全量特征", "LGBM多分类")] = metrics(y[te], p_mal)
    print(f"  全量特征    LGBM多分类 PR-AUC={matrix[('全量特征','LGBM多分类')]['pr_auc']:.3f} "
          f"F1*={matrix[('全量特征','LGBM多分类')]['f1_best']:.3f}")

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=20000, min_df=2)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
    lr.fit(vec.fit_transform(df["raw"].values[tr]), y[tr])
    matrix[("TF-IDF字符n-gram", "LR")] = metrics(
        y[te], lr.predict_proba(vec.transform(df["raw"].values[te]))[:, 1])
    s_rule = C.rule_score(df, feats)
    matrix[("关键词规则", "—")] = metrics(y[te], s_rule[te])
    print(f"  TF-IDF char-ngram PR-AUC={matrix[('TF-IDF字符n-gram','LR')]['pr_auc']:.3f}")
    print(f"  关键词规则         PR-AUC={matrix[('关键词规则','—')]['pr_auc']:.3f}")

    pd.DataFrame([dict(group=g, model=m, **v) for (g, m), v in matrix.items()]).to_csv(
        RES / "q1q2_model_matrix.csv", index=False)

    base = metrics(y[te], p_mal)
    print(f"\n主模型（全量+多分类 LGBM）PR-AUC={base['pr_auc']:.3f} F1*={base['f1_best']:.3f}"
          f"（最优阈 {base['thr_best']:.2f}）")

    # ==================== Q3 按类别补位 ====================
    rule_cls = C.precise_rule_labels(df)[te]
    rout_cls = pred_cls.copy()
    override = 0
    for i in range(len(rout_cls)):
        if rule_cls[i] is not None and rout_cls[i] == 0:
            rout_cls[i] = C.CLS2ID[rule_cls[i]]
            override += 1
    p_rout = np.maximum(p_mal, np.where(rout_cls > 0, 0.9, 0.0))
    rout = metrics(y[te], p_rout)

    s_union = np.maximum(s_rule[te], np.where(p_mal >= 0.5, 1.0, 0.0))
    union = metrics(y[te], s_union)
    pc_model, pc_route = per_class(ycl[te], pred_cls), per_class(ycl[te], rout_cls)
    pc_union = per_class(ycl[te], np.where(s_union >= 0.5, pred_cls, 0))

    pd.DataFrame([dict(scheme="纯模型", **base), dict(scheme="全局并集融合", **union),
                  dict(scheme="按类别补位", **rout)]).to_csv(RES / "q3_routing.csv", index=False)
    pd.DataFrame({"cls": [d["cls"] for d in pc_model],
                  "support": [d["support"] for d in pc_model],
                  "f1_model": [d["f1"] for d in pc_model],
                  "f1_union": [d["f1"] for d in pc_union],
                  "f1_route": [d["f1"] for d in pc_route]}).to_csv(RES / "q3_per_class.csv", index=False)
    print(f"Q3 按类别补位 F1* {base['f1_best']:.3f}→{rout['f1_best']:.3f}（补位 {override} 条）"
          f" | 并集 {union['f1_best']:.3f}")

    # ==================== Q4 三档分流（按保留音量分位） ====================
    mal = y[te] == 1
    iso = IsolationForest(n_estimators=200, contamination=0.04, random_state=42, n_jobs=4)
    iso.fit(X[tr][y[tr] == 0])
    s_if = -iso.score_samples(X[te])
    s_if = (s_if - s_if.min()) / (s_if.max() - s_if.min() + 1e-9)

    order = np.argsort(-p_mal)
    rank = np.empty(len(p_mal), dtype=int)
    rank[order] = np.arange(len(p_mal))

    rows = []
    for auto_f in [0.01, 0.02, 0.03, 0.05]:
        for gray_f in [0.02, 0.05, 0.10, 0.20]:
            n_auto = int(len(y[te]) * auto_f)
            n_gray = int(len(y[te]) * gray_f)
            auto = rank < n_auto
            gray = (rank >= n_auto) & (rank < n_auto + n_gray)
            drop = rank >= n_auto + n_gray
            if n_auto == 0 or not drop.any():
                continue
            thr_if = np.quantile(s_if[drop], 0.9)
            rescued = drop & (s_if >= thr_if)
            rows.append(dict(auto_frac=auto_f, gray_frac=gray_f,
                             auto_ratio=auto.mean(), gray_ratio=gray.mean(), drop_ratio=drop.mean(),
                             auto_precision=float(y[te][auto].mean()),
                             auto_recall=float(mal[auto].sum() / mal.sum()),
                             drop_miss=float(mal[drop].sum() / mal.sum()),
                             rescue_add=float(rescued.mean()),
                             drop_miss_after_rescue=float((mal & drop & ~rescued).sum() / mal.sum())))
    tdf = pd.DataFrame(rows)
    tdf.to_csv(RES / "q4_triage.csv", index=False)
    ok = tdf[tdf.drop_miss_after_rescue <= 0.02].sort_values("gray_ratio")
    print(f"Q4 满足丢弃段漏报≤2% 的组合 {len(ok)}/{len(tdf)} 个")
    if len(ok):
        b = ok.iloc[0]
        print(f"   最优：直出 {b.auto_frac*100:.0f}%（精确率 {b.auto_precision:.3f}）"
              f" 深挖 {b.gray_frac*100:.0f}% 丢弃 {b.drop_ratio*100:.1f}%"
              f" → 补召回 +{b.rescue_add*100:.2f}%，漏报 {b.drop_miss_after_rescue*100:.2f}%")

    # ==================== Q5 跨源泛化 ====================
    src = df["source"].values
    cross = []
    for held in sorted(set(src)):
        m_tr = (src != held) & (np.arange(n) < cut)
        m_te = (src == held) & (np.arange(n) >= cut)
        if m_tr.sum() < 100 or m_te.sum() < 20:
            continue
        mm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                class_weight="balanced", random_state=42, verbose=-1)
        mm.fit(X[m_tr], y[m_tr])
        pp = mm.predict_proba(X[m_te])[:, 1]
        cross.append(dict(held_out=held, n_train=int(m_tr.sum()), n_test=int(m_te.sum()),
                          pos_rate=float(y[m_te].mean()), **metrics(y[m_te], pp)))
        print(f"  留出 {held:<9} PR-AUC={cross[-1]['pr_auc']:.3f} F1*={cross[-1]['f1_best']:.3f}")
    pd.DataFrame(cross).to_csv(RES / "q5_cross_source.csv", index=False)

    # ==================== Q6 抗扰动 ====================
    rng = np.random.default_rng(7)

    def perturb(s):
        s = RE_IPX.sub(lambda _: f"{rng.integers(11,220)}.{rng.integers(0,255)}."
                                  f"{rng.integers(0,255)}.{rng.integers(1,254)}", s)
        s = re.sub(r"port \d{4,5}", lambda _: f"port {rng.integers(40000,65000)}", s)
        s = re.sub(r"\[\d{2,6}\]", lambda _: f"[{rng.integers(1000,32000)}]", s)
        s = re.sub(r'"bytes_(out|in)":\d+',
                   lambda m: f'"bytes_{m.group(1)}":{rng.integers(100,2000000)}', s)
        s = re.sub(r'"dport":\d+', lambda _: f'"dport":{rng.integers(1,65535)}', s)
        s = re.sub(r"session \d+", lambda _: f"session {rng.integers(100,9999)}", s)
        return s

    test_mask = np.arange(n) >= cut
    cond = {"原始": base}

    d2 = df.copy()
    d2.loc[test_mask, "raw"] = d2.loc[test_mask, "raw"].map(perturb)
    _, f2 = C.build_features(d2)
    cond["扰动未归一化"] = metrics(y[te], lgb_mc.predict_proba(f2[C.ALL_FEATS].values[te])[:, 1:].sum(axis=1))

    d3 = df.copy()
    d3["raw"] = d3["raw"].map(normalize_vars)
    _, f3 = C.build_features(d3)
    X3 = f3[C.ALL_FEATS].values
    m3 = lgb.LGBMClassifier(objective="multiclass", num_class=len(C.CLASSES),
                            n_estimators=400, learning_rate=0.05, num_leaves=31,
                            min_child_samples=15, class_weight="balanced",
                            random_state=42, verbose=-1)
    m3.fit(X3[tr], ycl[tr])
    cond["归一化（干净）"] = metrics(y[te], 1 - m3.predict_proba(X3[te])[:, 0])

    d4 = d3.copy()
    d4.loc[test_mask, "raw"] = d4.loc[test_mask, "raw"].map(perturb)
    _, f4 = C.build_features(d4)
    cond["归一化+扰动"] = metrics(y[te], 1 - m3.predict_proba(f4[C.ALL_FEATS].values[te])[:, 0])

    pd.DataFrame([dict(condition=k, **v) for k, v in cond.items()]).to_csv(
        RES / "q6_robustness.csv", index=False)
    print("\nQ6 抗扰动对照（PR-AUC / F1*）：")
    for k, v in cond.items():
        print(f"   {k:<14} PR-AUC={v['pr_auc']:.3f}  F1*={v['f1_best']:.3f}")

    # ==================== 图 ====================
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    gnames = list(groups)
    labels = ["LR", "RF", "LGBM", "LGBM多分类"]
    for j, mn in enumerate(labels):
        vals = [matrix.get((g, mn), {}).get("pr_auc", 0) for g in gnames]
        ax.bar(np.arange(len(gnames)) + (j - 1.5) * 0.2, vals, 0.2, label=mn)
    ax.set_xticks(range(len(gnames)))
    ax.set_xticklabels(gnames, fontsize=9)
    ax.axhline(matrix[("关键词规则", "—")]["pr_auc"], ls="--", c="gray", label="关键词规则")
    ax.set_ylabel("PR-AUC")
    ax.set_title("Model x feature-group (PR-AUC, threshold-free)")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "model_matrix.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for af in [0.01, 0.02, 0.03, 0.05]:
        sub = tdf[tdf.auto_frac == af].sort_values("gray_frac")
        ax.plot(sub.gray_frac * 100, sub.drop_miss_after_rescue * 100, "o-", label=f"auto={af*100:.0f}%")
    ax.set_xlabel("share sent to deep analysis (%)")
    ax.set_ylabel("malicious lost in discard zone (%)")
    ax.set_title("Triage frontier (auto / gray / drop, with unsup. rescue)")
    ax.legend(fontsize=9); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "triage.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ks = list(cond)
    ax.bar(ks, [cond[k]["pr_auc"] for k in ks],
           color=["#4C78A8", "#E45756", "#72B7B2", "#54A24B"])
    for i, k in enumerate(ks):
        ax.text(i, cond[k]["pr_auc"] + .01, f"{cond[k]['pr_auc']:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1)
    ax.set_title("Robustness: variable perturbation vs normalization")
    plt.xticks(rotation=10, fontsize=9); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "robustness.png", dpi=160); plt.close(fig)

    print(f"\n结果写入 {RES}")


if __name__ == "__main__":
    main()
