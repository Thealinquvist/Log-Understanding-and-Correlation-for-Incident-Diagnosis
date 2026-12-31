#!/usr/bin/env python3
"""LUCID 第二轮实验 · C组：表示方式的"跨源稳定性"对比 + 数值块权重调优

两个问题：
  Q8 文本表示 vs 数值特征，跨日志源泛化时谁更稳？（决定架构是单通道还是双通道）
  Q9 混合模型里数值块权重多大才不拖累文本信号？

输出：results2/q8_representation_cross.csv, results2/q9_block_weight.csv, 图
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
    ap = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    prec, rec, thrs = precision_recall_curve(y, p)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(np.argmax(f1s))
    return dict(pr_auc=ap, f1_best=float(f1s[i]))


def main():
    df, feats = C.load_data()
    n = len(df)
    cut = int(n * 0.7)
    y = df["y"].values
    src = df["source"].values
    nfeat = feats[C.ALL_FEATS].values

    # ---------- Q8 表示方式的跨源稳定性 ----------
    rows = []
    for held in sorted(set(src)):
        m_tr = (src != held) & (np.arange(n) < cut)
        m_te = (src == held) & (np.arange(n) >= cut)
        if m_tr.sum() < 100 or m_te.sum() < 20 or len(np.unique(y[m_te])) < 2:
            continue
        # 文本表示
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=40000, min_df=2)
        A = v.fit_transform(df["raw"].values[m_tr])
        B = v.transform(df["raw"].values[m_te])
        m1 = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
        m1.fit(A, y[m_tr])
        r_text = ev(y[m_te], m1.predict_proba(B)[:, 1])
        # 数值特征
        sc = StandardScaler()
        Ntr = sc.fit_transform(nfeat[m_tr])
        Nte = sc.transform(nfeat[m_te])
        m2 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                class_weight="balanced", random_state=42, verbose=-1)
        m2.fit(Ntr, y[m_tr])
        r_num = ev(y[m_te], m2.predict_proba(Nte)[:, 1])
        rows.append(dict(held_out=held, n_test=int(m_te.sum()),
                         text_pr_auc=r_text["pr_auc"], text_f1=r_text["f1_best"],
                         num_pr_auc=r_num["pr_auc"], num_f1=r_num["f1_best"]))
        print(f"  留出 {held:<9} 文本 PR-AUC={r_text['pr_auc']:.3f}  数值 PR-AUC={r_num['pr_auc']:.3f}")

    # 同源（随机时间切分）下的参考
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=40000, min_df=2)
    A0 = v.fit_transform(df["raw"].values[:cut])
    B0 = v.transform(df["raw"].values[cut:])
    m0 = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
    m0.fit(A0, y[:cut])
    same_text = ev(y[cut:], m0.predict_proba(B0)[:, 1])
    sc0 = StandardScaler()
    m0n = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                             class_weight="balanced", random_state=42, verbose=-1)
    m0n.fit(sc0.fit_transform(nfeat[:cut]), y[:cut])
    same_num = ev(y[cut:], m0n.predict_proba(sc0.transform(nfeat[cut:]))[:, 1])
    print(f"  同源参考      文本 PR-AUC={same_text['pr_auc']:.3f}  数值 PR-AUC={same_num['pr_auc']:.3f}")

    cdf = pd.DataFrame(rows)
    cdf.to_csv(RES / "q8_representation_cross.csv", index=False)
    ref = pd.DataFrame([dict(held_out="同源（时间切分）", n_test=int(n - cut),
                             text_pr_auc=same_text["pr_auc"], text_f1=same_text["f1_best"],
                             num_pr_auc=same_num["pr_auc"], num_f1=same_num["f1_best"])])
    pd.concat([ref, cdf]).to_csv(RES / "q8_with_reference.csv", index=False)

    # ---------- Q9 数值块权重调优 ----------
    v2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=40000, min_df=2)
    Ttr = v2.fit_transform(df["raw"].values[:cut])
    Tte = v2.transform(df["raw"].values[cut:])
    sc2 = StandardScaler()
    Ntr = sc2.fit_transform(nfeat[:cut])
    Nte = sc2.transform(nfeat[cut:])

    wrows = []
    for w in [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
        Xtr = hstack([Ttr, csr_matrix(Ntr * w)]).tocsr()
        Xte = hstack([Tte, csr_matrix(Nte * w)]).tocsr()
        m = LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0)
        m.fit(Xtr, y[:cut])
        r = ev(y[cut:], m.predict_proba(Xte)[:, 1])
        wrows.append(dict(numeric_block_weight=w, **r))
        print(f"  数值块权重 {w:<5} PR-AUC={r['pr_auc']:.3f}  F1*={r['f1_best']:.3f}")
    wdf = pd.DataFrame(wrows)
    wdf.to_csv(RES / "q9_block_weight.csv", index=False)

    # ---------- 图 ----------
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = ["同源"] + list(cdf.held_out)
    tv = [same_text["pr_auc"]] + list(cdf.text_pr_auc)
    nv = [same_num["pr_auc"]] + list(cdf.num_pr_auc)
    x = np.arange(len(labels))
    ax.bar(x - 0.18, tv, 0.36, label="文本表示 (TF-IDF+LR)")
    ax.bar(x + 0.18, nv, 0.36, label="数值特征 (LGBM)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontSize=0) if False else ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("PR-AUC")
    ax.set_title("Cross-source stability: text representation vs numeric features")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "cross_source_representation.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(wdf.numeric_block_weight, wdf.pr_auc, "o-")
    for _, r in wdf.iterrows():
        ax.annotate(f"{r.pr_auc:.3f}", (r.numeric_block_weight, r.pr_auc),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xlabel("numeric block weight"); ax.set_ylabel("PR-AUC")
    ax.set_title("Hybrid: find the weight that does not dilute text signal")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "block_weight.png", dpi=160); plt.close(fig)

    print(f"\n结果写入 {RES}")


if __name__ == "__main__":
    main()
