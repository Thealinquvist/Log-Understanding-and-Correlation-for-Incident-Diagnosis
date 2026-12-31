#!/usr/bin/env python3
"""真实数据（Mordor）前期实验：事件级检出 + 遮蔽消融 + 阶段覆盖。

设计说明（必读，答辩要交代口径）：
  · 标签为**弱标签**：每个 LSASS campaign 里，访问 lsass 的"稀有源进程"就是攻击载荷
    （winx64_payload.exe / procdump / sharpdump / nanodump / outflank-dumpert），
    其访问事件为唯一正例；同 campaign 内其余事件为背景（负例）。
  · 真实包没有官方良性基线，因此**不计算误报率**，只计算"要翻多少条才能捞到"
    即 Recall@K，以及跨 campaign 的留一泛化。
  · 遮蔽消融：把载荷/工具名替换成 <TOOL> 后再跑，量化"模型学到的是攻击本质还是名字"。
"""
import pandas as pd, numpy as np, re, json, os, sys
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "results3")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(BASE, "data", "mordor", "parsed.csv.gz")

TOOL_RE = re.compile(
    r"(winx64_payload|procdump64?|sharpdump|nanodump(\.x64)?|outflank-dumpert|dumpert|mimikatz)", re.I)

# 关键词规则基线（模拟 Sigma / 商业 SIEM 的常见写法：命中即告警）
RULES = [
    (r"lsass\.exe", 0.7), (r"procdump", 0.9), (r"mimikatz", 0.95), (r"nanodump", 0.9),
    (r"sharpdump", 0.9), (r"dumpert", 0.9), (r"\.dmp\b", 0.8), (r"sekurlsa", 0.95),
    (r"comsvcs\.dll", 0.85), (r"minidump", 0.85), (r"vssadmin", 0.8), (r"ntds\.dit", 0.9),
    (r"Invoke-Mimikatz", 0.95), (r"psexec", 0.6), (r"whoami", 0.3), (r"-enc\b", 0.5),
]


def rule_score(msg):
    s = 0.0
    for pat, w in RULES:
        if re.search(pat, msg, re.I):
            s = max(s, w)
    return s


def build():
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    w = df[~df.source_file.str.contains("zeek")].copy()
    w = w[w.campaign.str.startswith("LSASS")].copy()
    w["ts"] = pd.to_datetime(w.ts, errors="coerce", utc=True)
    w = w.dropna(subset=["ts"])

    rows = []
    info = {}
    for camp, g in w.groupby("campaign"):
        # 找稀有源进程（访问 lsass 且来源不在 system32）
        ls = g[(g.event_id == "10") & g.message.str.contains("lsass", case=False)]
        src = ls.message.str.extract(r"SourceImage: ([^\r\n]+)", expand=False).fillna("").str.lower()
        cnt = src.value_counts()
        LEGIT = {"lsass.exe", "svchost.exe", "vboxservice.exe", "wmiprvse.exe",
                 "tasklist.exe", "compattelrunner.exe", "services.exe", "msmpeng.exe",
                 "csrss.exe", "wininit.exe", "explorer.exe", "dllhost.exe",
                 "sihost.exe", "taskhostw.exe", "svchost.exe"}
        rare = [i for i, n in cnt.items()
                if i and n <= 20 and i.split("\\")[-1].lower() not in LEGIT]
        mask = src.isin(rare)
        pos_idx = g.index[ls.index.isin(g.index)][mask.values[:len(ls)]] if False else g.loc[g.index.isin(ls[mask].index)].index
        y = pd.Series(0, index=g.index)
        y.loc[pos_idx] = 1
        rows.append(pd.DataFrame({"campaign": camp, "ts": g.ts, "msg": g.message,
                                  "eid": g.event_id, "host": g.host, "y": y}))
        info[camp] = {"n": len(g), "pos": int(y.sum()), "tools": rare[:3],
                      "span_min": round((g.ts.max() - g.ts.min()).total_seconds() / 60, 1)}
    d = pd.concat(rows)
    return d, info


def vectorize(train_txt, test_txt, n_feat=2 ** 18):
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 4), n_features=n_feat,
                           alternate_sign=False, norm="l2", lowercase=True)
    return hv.transform(train_txt), hv.transform(test_txt)


def recall_at_k(scores, y, ks=(50, 100, 500, 1000, 5000)):
    order = np.argsort(-scores)
    yy = np.asarray(y)[order]
    hit = np.cumsum(yy)
    total = yy.sum()
    out = {}
    for k in ks:
        k = min(k, len(yy))
        out[f"recall@{k}"] = float(hit[k - 1] / total) if total else np.nan
    # 捞全所有正例所需条数
    idx = np.where(yy == 1)[0]
    out["n_pos"] = int(total)
    out["k_to_full"] = int(idx[-1] + 1) if len(idx) else -1
    out["pop"] = int(len(yy))
    return out


def run(mask=False, tag="base"):
    d, info = build()
    txt = d.msg.str.slice(0, 220)
    if mask:
        txt = txt.str.replace(TOOL_RE, "<TOOL>", regex=True)
    camps = sorted(d.campaign.unique())
    res = []
    for held in camps:
        tr = d.campaign != held
        te = d.campaign == held
        # 训练集负例下采样（保留全部正例），加速且不影响测试集排序口径
        pos_tr = tr & (d.y == 1)
        neg_tr = tr & (d.y == 0)
        neg_idx = neg_tr[neg_tr].sample(n=min(15000, int(neg_tr.sum())), random_state=0).index
        keep = pos_tr[pos_tr].index.union(neg_idx)
        tr = d.index.isin(keep)
        Xtr, Xte = vectorize(txt[tr], txt[te])
        clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=5, tol=None,
                            random_state=0, class_weight="balanced")
        clf.fit(Xtr, d.y[tr])
        p = clf.predict_proba(Xte)[:, 1]
        r = recall_at_k(p, d.y[te].values)
        r["campaign"] = held
        r["method"] = "LUCID-文本模型"
        res.append(r)
        # 规则基线
        rs = np.array([rule_score(m) for m in txt[te]])
        r2 = recall_at_k(rs, d.y[te].values)
        r2["campaign"] = held
        r2["method"] = "关键词规则"
        res.append(r2)
    df = pd.DataFrame(res)
    df["mask"] = mask
    df.to_csv(os.path.join(OUT, f"table1_recall_{tag}.csv"), index=False)
    print(f"\n=== [{tag}] 遮蔽={mask} ===")
    print(df.groupby("method")[["recall@100", "recall@500", "recall@1000", "k_to_full", "n_pos", "pop"]].mean().round(3).to_string())
    return df, info


if __name__ == "__main__":
    d, info = build()
    print("=== 语料与弱标签 ===")
    for k, v in info.items():
        print(f"  {k}: {v['n']:,} 条 / 正例 {v['pos']} / 跨度 {v['span_min']} 分钟 / 载荷 {v['tools']}")
    print(f"  合计 {len(d):,} 条，正例 {int(d.y.sum())} 条（{d.y.mean()*100:.4f}%）")

    df1, _ = run(mask=False, tag="nomask")
    df2, _ = run(mask=True, tag="masked")

    # 汇总遮蔽消融
    a = df1.groupby("method")[["recall@100", "recall@1000"]].mean()
    b = df2.groupby("method")[["recall@100", "recall@1000"]].mean()
    ab = pd.concat({"未遮蔽": a, "已遮蔽": b}, axis=1)
    ab.columns = [f"{x[0]}_{x[1]}" for x in ab.columns]
    ab["掉幅_recall@100"] = ab["未遮蔽_recall@100"] - ab["已遮蔽_recall@100"]
    ab.to_csv(os.path.join(OUT, "table2_masking_ablation.csv"))
    print("\n=== 遮蔽消融 ===")
    print(ab.round(3).to_string())
