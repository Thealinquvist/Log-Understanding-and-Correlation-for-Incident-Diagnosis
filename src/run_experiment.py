#!/usr/bin/env python3
"""LUCID 前期可行性实验 —— 四组对照

A 纯规则（关键词/正则）
B LightGBM 多分类（7 类：正常 + 6 类攻击）
C 无监督（孤立森林，仅用正常样本训练，模拟"零标注"场景）
D 融合（规则 OR LightGBM）

评测：逐类 P/R/F1、二分类指标、降噪预算曲线（保留 3%/5%/10% 时的召回）、灰度区占比
防泄漏：按时间切分前 70% 训练 / 后 30% 测试；所有上下文特征只用历史
输出：results/metrics.csv, results/per_class.csv, results/budget.csv, results/figures/*.png
"""
import math
import re
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "corpus.csv"
RES = ROOT / "results"
FIG = RES / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

ATTACKS = ["brute_force", "web_sqli", "webshell", "privesc", "lateral", "c2"]
CLASSES = ["none"] + ATTACKS

RE_IP = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
RE_NUM = re.compile(r"\b\d{2,}\b")
RE_HEX = re.compile(r"0x[0-9a-fA-F]+")
RE_PATH = re.compile(r"/[\w\.\-/]{3,}")

SQLI_TOK = ["union select", "sleep(", "information_schema", "or 1=1", "and 1=1", "%27", "' or ", "--"]
CMD_TOK = ["whoami", "cat /etc/passwd", "ls -la", "uname -a", "cmd.exe /c", "net user", "mimikatz"]


def entropy(s):
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def template_id(row):
    s = row["raw"].lower()
    for evt in ("time", "ts"):
        s = re.sub(rf'"{evt}":"[^"]*"', "", s)
    s = re.sub(r"\d{1,2}:\d{2}:\d{2}", "<T>", s)
    s = RE_IP.sub("<IP>", s)
    s = RE_HEX.sub("<HEX>", s)
    s = RE_PATH.sub("<PATH>", s)
    s = RE_NUM.sub("<N>", s)
    s = re.sub(r"[0-9a-f]{16,}", "<BIGHEX>", s)
    s = re.sub(r"\s+", " ", s)
    return hash(s.strip()) % (10 ** 8)


def field(raw, key):
    m = re.search(rf'"{key}":\s*"?([^",}}]+)', raw)
    return m.group(1) if m else None


def build_features(df):
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)

    feats = pd.DataFrame(index=df.index)
    raw = df["raw"].fillna("")
    low = raw.str.lower()

    # ---- 行内文本特征 ----
    feats["text_len"] = raw.str.len()
    feats["entropy"] = raw.map(entropy)
    feats["digit_ratio"] = raw.map(lambda s: sum(ch.isdigit() for ch in s) / max(len(s), 1))
    feats["url_param_entropy"] = raw.map(
        lambda s: entropy(s.split("?", 1)[1].split(" ")[0]) if "?" in s else 0.0)
    def path_depth(s):
        for p in s.split(" "):
            if p.startswith("/") and len(p) > 1:
                return p.count("/")
        return 0
    feats["url_path_depth"] = raw.map(path_depth)
    feats["has_sqli_token"] = low.map(lambda s: int(any(t in s for t in SQLI_TOK)))
    feats["has_cmd_token"] = low.map(lambda s: int(any(t in s for t in CMD_TOK)))
    feats["has_shell_ext"] = low.map(lambda s: int(bool(re.search(r"\.php[?\s\"]|\.jsp[?\s\"]", s))))
    feats["ua_is_script"] = low.map(
        lambda s: int(any(t in s for t in ("sqlmap", "curl/", "python-requests", "nikto", "nmap"))))
    feats["is_post"] = low.map(lambda s: int('"post ' in s))
    feats["resp_code"] = raw.map(lambda s: int(s.split('"')[2].strip().split(" ")[0])
                                 if s.count('"') >= 3 and s.split('"')[2].strip()[:1].isdigit() else -1)
    feats["resp_bytes"] = raw.map(lambda s: int(s.split('"')[2].strip().split(" ")[1])
                                  if s.count('"') >= 3 and len(s.split('"')[2].strip().split(" ")) > 1
                                  and s.split('"')[2].strip().split(" ")[1].isdigit() else -1)

    # ---- 结构化字段 ----
    eid_map = {4624: 1, 4625: 2, 4688: 3, 4672: 4, 7045: 5, 5140: 6, 4648: 7, 22: 8, 4634: 9}
    feats["event_id"] = df["raw"].map(lambda s: eid_map.get(int(field(s, "EventID")), 0)
                                      if field(s, "EventID") else 0)
    feats["logon_type"] = df["raw"].map(lambda s: int(field(s, "LogonType") or -1))
    feats["bytes_out"] = df["raw"].map(lambda s: int(field(s, "bytes_out") or -1))
    feats["bytes_in"] = df["raw"].map(lambda s: int(field(s, "bytes_in") or -1))
    feats["out_in_ratio"] = feats["bytes_out"] / feats["bytes_in"].clip(lower=1)
    feats["dst_port"] = df["raw"].map(lambda s: int(field(s, "dport") or -1))
    feats["is_private_src"] = df["raw"].map(
        lambda s: int(bool(re.match(r"10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.",
                                    field(s, "src") or ""))))
    dns = df["raw"].map(lambda s: field(s, "QueryName") or "")
    feats["dns_label_len"] = dns.map(lambda s: len(s.split(".")[0]) if s else 0)
    feats["dns_entropy"] = dns.map(entropy)
    feats["is_psexesvc"] = low.map(lambda s: int("psexesvc" in s))
    feats["is_privileged"] = low.map(lambda s: int("sedebugprivilege" in s))

    # ---- 上下文特征（仅用历史，防泄漏） ----
    df["src_ip"] = df["raw"].map(lambda s: RE_IP.search(s).group(0) if RE_IP.search(s) else "")
    is_fail = low.str.contains("failed password|authentication failure|check pass")
    secs = df["ts"].astype("int64") / 1e9
    feats["secs_since_prev_host"] = (
        df.groupby("host")["ts"].diff().dt.total_seconds().fillna(9999).clip(upper=9999))

    cnt_tpl = Counter()
    cnt_acct, fail_acct = Counter(), Counter()
    c_ip5, c_fail5, c_uniq_dst5, c_same_dst = [], [], [], []
    tmpl_rar, tmpl_new, acct_ratio = [], [], []
    win5 = defaultdict(list)     # ip -> [(t, is_fail)]
    dst_win = defaultdict(list)  # ip -> [(t, dst)]
    dst_cnt = defaultdict(list)  # dst -> [t]

    for i, r in df.iterrows():
        t, ip = secs[i], r["src_ip"]
        dst = field(r["raw"], "dst") or ""
        tpl = str(template_id(r))
        m = re.search(r"for (?:invalid user )?(\w+)", r["raw"])
        acct = field(r["raw"], "TargetUserName") or (m.group(1) if m else "")

        win5[ip] = [(s, f) for s, f in win5[ip] if t - s <= 300]
        dst_win[ip] = [(s, d) for s, d in dst_win[ip] if t - s <= 300]
        c_ip5.append(len(win5[ip]))
        c_fail5.append(sum(1 for _, f in win5[ip] if f))
        c_uniq_dst5.append(len({d for _, d in dst_win[ip] if d}))

        if dst:
            dst_cnt[dst] = [s for s in dst_cnt[dst] if t - s <= 600]
        c_same_dst.append(len(dst_cnt[dst]) if dst else 0)

        tmpl_rar.append(cnt_tpl[tpl])
        tmpl_new.append(1 if cnt_tpl[tpl] == 0 else 0)
        acct_ratio.append(fail_acct[acct] / max(cnt_acct[acct], 1) if acct else 0.0)

        win5[ip].append((t, bool(is_fail[i])))
        if dst:
            dst_win[ip].append((t, dst))
            dst_cnt[dst].append(t)
        cnt_tpl[tpl] += 1
        cnt_acct[acct] += 1
        if is_fail[i]:
            fail_acct[acct] += 1

    feats["count_same_ip_5m"] = c_ip5
    feats["fail_count_same_ip_5m"] = c_fail5
    feats["uniq_dst_5m"] = c_uniq_dst5
    feats["same_dst_10m"] = c_same_dst
    feats["template_seen"] = tmpl_rar
    feats["is_new_template"] = tmpl_new
    feats["acct_fail_ratio"] = acct_ratio

    feats["hour"] = df["ts"].dt.hour
    # 端口罕见度只用训练段统计，避免未来信息泄漏
    cut0 = int(len(feats) * 0.7)
    port_freq = feats["dst_port"].iloc[:cut0].value_counts(normalize=True)
    feats["port_rarity"] = feats["dst_port"].map(port_freq).fillna(0)

    feats = feats.fillna(0).replace([np.inf, -np.inf], 0)
    return df, feats


# ------------------- 规则基线 -------------------
RULE_PATTERNS = [
    (r"failed password|authentication failure", 0.35),
    (r"union select|information_schema|sleep\(|or 1=1|and 1=1|%27", 0.95),
    (r"sqlmap|nikto", 0.9),
    (r"\.php\?c=|cmd\.php", 0.9),
    (r"psexesvc|EventID\":7045", 0.95),
    (r"EventID\":5140", 0.7),
    (r"sedebugprivilege|setcbprivilege", 0.6),
    (r"\"dport\":4444", 0.85),
    (r"w3wp\.exe.*cmd\.exe", 0.9),
    (r"COMMAND=/bin/bash", 0.5),
    (r"bytes_out\":\d{6,}", 0.5),
]


def rule_score(df, feats):
    raw = df["raw"].str.lower()
    score = np.zeros(len(df))
    for pat, w in RULE_PATTERNS:
        hit = raw.str.contains(pat, regex=True, na=False).values
        score = np.maximum(score, np.where(hit, w, 0))
    # 频次型规则：同 IP 5 分钟内失败 ≥20 次
    score = np.maximum(score, np.where(feats["fail_count_same_ip_5m"].values >= 20, 0.95, 0))
    score = np.maximum(score, np.where(feats["fail_count_same_ip_5m"].values >= 8, 0.5, 0))
    return score


def eval_at(y_true, score, thr=0.5):
    y_pred = (score >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return dict(accuracy=accuracy_score(y_true, y_pred), precision=p, recall=r, f1=f)


def budget_curve(y_true, score, budgets=(0.03, 0.05, 0.10, 0.20)):
    order = np.argsort(-score)
    out = {}
    n = len(score)
    for b in budgets:
        k = max(1, int(n * b))
        sel = order[:k]
        tp = y_true[sel].sum()
        out[b] = dict(retain=b, recall=tp / max(y_true.sum(), 1), precision=tp / k)
    return out


def main():
    df = pd.read_csv(DATA)
    df["y"] = (df["attack_type"] != "none").astype(int)
    df, feats = build_features(df)

    n = len(df)
    cut = int(n * 0.7)
    tr, te = slice(0, cut), slice(cut, n)
    print(f"语料 {n} 条，训练 {cut} 条，测试 {n-cut} 条（按时间切分）")
    print(f"测试集恶意 {df['y'].values[te].sum()} 条 / {n-cut}")

    y = df["y"].values
    ycls = df["attack_type"].map({c: i for i, c in enumerate(CLASSES)}).values
    X = feats.values
    Xtr, Xte = X[tr], X[te]
    ytr, yte = y[tr], y[te]

    results, per_class, budgets = {}, {}, {}

    # ---- A 规则 ----
    sA = rule_score(df, feats)
    results["A_规则"] = eval_at(yte, sA[te])
    budgets["A_规则"] = budget_curve(yte, sA[te])

    # ---- B LightGBM 多分类 ----
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(CLASSES), n_estimators=400,
        learning_rate=0.05, num_leaves=31, min_child_samples=15,
        class_weight="balanced", subsample=0.9, colsample_bytree=0.9,
        random_state=42, verbose=-1)
    model.fit(Xtr, ycls[tr])
    prob = model.predict_proba(Xte)
    p_mal = 1 - prob[:, CLASSES.index("none")]
    results["B_LightGBM"] = eval_at(yte, p_mal)
    budgets["B_LightGBM"] = budget_curve(yte, p_mal)

    pred_cls = model.predict(Xte)
    pr, rc, f1, sup = precision_recall_fscore_support(
        ycls[te], pred_cls, labels=range(len(CLASSES)), zero_division=0)
    per_class["B_LightGBM"] = [
        dict(label=CLASSES[i], precision=pr[i], recall=rc[i], f1=f1[i], support=int(sup[i]))
        for i in range(len(CLASSES))]

    # ---- C 孤立森林（只用正常样本训练） ----
    iso = IsolationForest(n_estimators=200, contamination=0.04, random_state=42, n_jobs=4)
    norm_mask = ytr == 0
    iso.fit(Xtr[norm_mask])
    sC = -iso.score_samples(Xte)
    sC = (sC - sC.min()) / (sC.max() - sC.min() + 1e-9)
    results["C_孤立森林"] = eval_at(yte, sC)
    budgets["C_孤立森林"] = budget_curve(yte, sC)

    # ---- D 融合（简单并集：规则 OR 模型） ----
    sD = np.maximum(sA[te], np.where(p_mal >= 0.5, 1.0, 0.0))
    results["D_并集融合"] = eval_at(yte, sD)
    budgets["D_并集融合"] = budget_curve(yte, sD)
    fused_cls = np.where(sD >= 0.5, model.predict(Xte), 0)
    pr2, rc2, f12, sup2 = precision_recall_fscore_support(
        ycls[te], fused_cls, labels=range(len(CLASSES)), zero_division=0)
    per_class["D_并集融合"] = [
        dict(label=CLASSES[i], precision=pr2[i], recall=rc2[i], f1=f12[i], support=int(sup2[i]))
        for i in range(len(CLASSES))]

    # ---- E 融合（加权：0.75*模型 + 0.25*规则） ----
    sE = 0.75 * p_mal + 0.25 * sA[te]
    results["E_加权融合"] = eval_at(yte, sE)
    budgets["E_加权融合"] = budget_curve(yte, sE)
    fused_cls_e = np.where(sE >= 0.5, model.predict(Xte), 0)
    pr3, rc3, f13, sup3 = precision_recall_fscore_support(
        ycls[te], fused_cls_e, labels=range(len(CLASSES)), zero_division=0)
    per_class["E_加权融合"] = [
        dict(label=CLASSES[i], precision=pr3[i], recall=rc3[i], f1=f13[i], support=int(sup3[i]))
        for i in range(len(CLASSES))]

    # ---- 灰度区占比（LightGBM） ----
    gray = float(((p_mal >= 0.3) & (p_mal < 0.9)).mean())

    # 保存
    pd.DataFrame(results).T.to_csv(RES / "metrics.csv")
    pd.DataFrame({m: {v["label"]: v["f1"] for v in rows} for m, rows in per_class.items()}).to_csv(
        RES / "per_class_f1.csv")
    pd.concat({m: pd.DataFrame(b).T for m, b in budgets.items()}).to_csv(RES / "budget.csv")

    # 特征重要度
    imp = pd.Series(model.feature_importances_, index=feats.columns).sort_values(ascending=False)
    imp.head(20).to_csv(RES / "feature_importance.csv")

    # ---------- 图 ----------
    plt.rcParams["axes.unicode_minus"] = False
    # 1 逐类 F1
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(CLASSES))
    for m, rows in list(per_class.items())[:2]:
        ax.bar(x + (0.0 if m == "B_LightGBM" else 0.35), [v["f1"] for v in rows], 0.35, label=m)
    ax.set_xticks(x + 0.17)
    ax.set_xticklabels(CLASSES, rotation=20)
    ax.set_ylabel("F1"); ax.set_title("Per-class F1 (test set, time-split)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "per_class_f1.png", dpi=160); plt.close(fig)

    # 2 预算曲线
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, b in budgets.items():
        bs = sorted(b)
        ax.plot([bb * 100 for bb in bs], [b[bb]["recall"] for bb in bs], "o-", label=m)
    ax.set_xlabel("Retained log volume (%)"); ax.set_ylabel("Recall of malicious logs")
    ax.set_title("Noise-reduction budget curve"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "budget_curve.png", dpi=160); plt.close(fig)

    # 3 分数分布
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(p_mal[yte == 0], bins=40, alpha=.6, label="normal", log=True)
    ax.hist(p_mal[yte == 1], bins=40, alpha=.6, label="malicious", log=True)
    ax.axvline(0.3, ls="--", c="gray"); ax.axvline(0.9, ls="--", c="gray")
    ax.set_xlabel("LightGBM P(malicious)"); ax.set_ylabel("count (log)")
    ax.set_title("Score distribution & triage thresholds"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "score_dist.png", dpi=160); plt.close(fig)

    # ---------- 打印 ----------
    print("\n=== 二分类指标（阈值 0.5）===")
    print(f"{'方案':<14}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}")
    for k, v in results.items():
        print(f"{k:<14}{v['accuracy']:>8.3f}{v['precision']:>8.3f}{v['recall']:>8.3f}{v['f1']:>8.3f}")

    print("\n=== 逐类 F1 ===")
    hdr = f"{'class':<12}" + "".join(f"{m:>16}" for m in per_class)
    print(hdr)
    for i, c in enumerate(CLASSES):
        line = f"{c:<12}"
        for m in per_class:
            line += f"{per_class[m][i]['f1']:>16.3f}"
        print(line)

    print("\n=== 降噪预算（保留比例 → 召回）===")
    for m, b in budgets.items():
        s = "  ".join(f"{int(k*100)}%→{v['recall']:.3f}" for k, v in sorted(b.items()))
        print(f"{m:<14}{s}")

    print(f"\n灰度区占比（0.3≤p<0.9）: {gray*100:.2f}%")
    print("\n=== Top10 特征 ===")
    print(imp.head(10).to_string())

    summary = dict(n=n, n_test=n - cut, mal_test=int(yte.sum()), gray_ratio=gray,
                   metrics={k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()},
                   per_class=per_class,
                   budgets={m: {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in b.items()}
                            for m, b in budgets.items()})
    with open(RES / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n结果已写入 {RES}")


if __name__ == "__main__":
    main()
