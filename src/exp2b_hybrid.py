#!/usr/bin/env python3
"""LUCID 第二轮实验 · B组：文本表示 + 结构化特征的混合模型

背景：A组发现 TF-IDF 字符 n-gram + LR 的 PR-AUC(0.940) 高于 30 维手工特征模型(0.727)，
说明手工特征丢掉了大量模板级信息。本组验证"文本表示 ⊕ 数值特征"能否超过两者。

对照：
  1) 仅 TF-IDF + LR
  2) 仅数值特征 + LGBM
  3) TF-IDF ⊕ 数值 + LR
  4) TF-IDF ⊕ 数值 + LGBM
  5) 关键词规则（基线）
输出：results2/q7_hybrid.csv, results2/figures/hybrid.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RES = C.RES2
FIG = RES / "figures"


def ev(y, p):
    ap = float(average_precision_score(y, p))
    prec, rec, thrs = precision_recall_curve(y, p)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(np.argmax(f1s))
    return dict(pr_auc=ap, f1_best=float(f1s[i]), thr_best=float(thrs[min(i, len(thrs) - 1)]))


def main():
    df, feats = C.load_data()
    n = len(df)
    cut = int(n * 0.7)
    tr, te = np.arange(cut), np.arange(cut, n)
    y = df["y"].values

    # 文本表示：字符 n-gram（对日志这种含大量符号与缩写的内容比词级更稳）
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=60000, min_df=2)
    Ttr = vec.fit_transform(df["raw"].values[tr])
    Tte = vec.transform(df["raw"].values[te])

    # 数值特征：标准化
    sc = StandardScaler()
    Ntr = sc.fit_transform(feats[C.ALL_FEATS].values[tr])
    Nte = sc.transform(feats[C.ALL_FEATS].values[te])

    Htr = hstack([Ttr, csr_matrix(Ntr)]).tocsr()
    Hte = hstack([Tte, csr_matrix(Nte)]).tocsr()

    out = {}
    # 1 仅文本
    m1 = LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0)
    m1.fit(Ttr, y[tr])
    out["仅TF-IDF+LR"] = ev(y[te], m1.predict_proba(Tte)[:, 1])
    # 2 仅数值
    m2 = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                            class_weight="balanced", random_state=42, verbose=-1)
    m2.fit(Ntr, y[tr])
    out["仅数值特征+LGBM"] = ev(y[te], m2.predict_proba(Nte)[:, 1])
    # 3 混合 + LR
    m3 = LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0)
    m3.fit(Htr, y[tr])
    out["混合+LR"] = ev(y[te], m3.predict_proba(Hte)[:, 1])
    # 4 混合 + LGBM
    m4 = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31,
                            colsample_bytree=0.4, class_weight="balanced",
                            random_state=42, verbose=-1)
    m4.fit(Htr, y[tr])
    out["混合+LGBM"] = ev(y[te], m4.predict_proba(Hte)[:, 1])
    # 5 规则
    out["关键词规则"] = ev(y[te], C.rule_score(df, feats)[te])

    print(f"{'方案':<18}{'PR-AUC':>9}{'F1*':>8}{'最优阈':>8}")
    for k, v in out.items():
        print(f"{k:<18}{v['pr_auc']:>9.3f}{v['f1_best']:>8.3f}{v['thr_best']:>8.2f}")

    pd.DataFrame([dict(model=k, **v) for k, v in out.items()]).to_csv(RES / "q7_hybrid.csv", index=False)

    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ks = list(out)
    ax.bar(ks, [out[k]["pr_auc"] for k in ks],
           color=["#9DA9B5", "#7A9FBF", "#4C78A8", "#2F5C8A", "#B4B4B4"])
    for i, k in enumerate(ks):
        ax.text(i, out[k]["pr_auc"] + .01, f"{out[k]['pr_auc']:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.05)
    ax.set_title("Text representation x numeric features (hybrid)")
    plt.xticks(rotation=10, fontsize=9)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "hybrid.png", dpi=160); plt.close(fig)
    print(f"\n结果写入 {RES}/q7_hybrid.csv")


if __name__ == "__main__":
    main()
