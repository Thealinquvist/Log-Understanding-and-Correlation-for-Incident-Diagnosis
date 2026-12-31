#!/usr/bin/env python3
"""真实数据结果作图 + APT29 攻击链还原 demo。"""
import pandas as pd, numpy as np, re, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R3 = os.path.join(BASE, "results3")
FIG = os.path.join(R3, "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- 图1：Recall@K 与 遮蔽消融 ----------
a = pd.read_csv(os.path.join(R3, "table1_recall_nomask.csv"))
b = pd.read_csv(os.path.join(R3, "table1_recall_masked.csv"))
KS = [100, 500, 1000, 5000]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for df, lab, ls in [(a, "w/o masking", "-"), (b, "with masking", "--")]:
    for m, c in [("LUCID-text model", "#2563eb"), ("keyword rules", "#dc2626")]:
        sub = df[df.method.str.contains("LUCID") if "LUCID" in m else df.method.str.contains("规则")]
        ys = [sub[f"recall@{k}"].mean() for k in KS]
        ax.plot(KS, ys, ls, marker="o", color=c,
                label=f"{m} ({lab})")
ax.set_xscale("log"); ax.set_xlabel("K = events reviewed (rank)")
ax.set_ylabel("Recall@K"); ax.set_ylim(0, 1.02)
ax.set_title("Real Windows telemetry: recall vs review budget", fontsize=10)
ax.grid(alpha=.3); ax.legend(fontsize=7)

ax = axes[1]
mt = pd.read_csv(os.path.join(R3, "table2_masking_ablation.csv"), index_col=0)
x = np.arange(len(mt)); w = 0.35
ax.bar(x - w/2, mt["未遮蔽_recall@100"], w, label="w/o masking", color="#2563eb")
ax.bar(x + w/2, mt["已遮蔽_recall@100"], w, label="with masking", color="#f59e0b")
ax.set_xticks(x); ax.set_xticklabels(["LUCID model", "keyword rules"], fontsize=9)
ax.set_ylabel("mean Recall@100"); ax.set_ylim(0, 0.8)
ax.set_title("Masking payload/tool names: who relies on names?", fontsize=10)
for i, v in enumerate(mt["未遮蔽_recall@100"]):
    ax.text(i - w/2, v + .015, f"{v:.2f}", ha="center", fontsize=8)
for i, v in enumerate(mt["已遮蔽_recall@100"]):
    ax.text(i + w/2, v + .015, f"{v:.2f}", ha="center", fontsize=8)
ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "real_recall_and_masking.png"), dpi=160)
print("saved real_recall_and_masking.png")

# ---------- 图2：APT29 攻击链时间线 ----------
df = pd.read_csv(os.path.join(BASE, "data/mordor/parsed.csv.gz"), dtype=str, keep_default_na=False)
w = df[~df.source_file.str.contains("zeek")]
ap = w[w.campaign == "apt29_day1"].copy()
ap["ts"] = pd.to_datetime(ap.ts, errors="coerce", utc=True)
ap = ap.dropna(subset=["ts"])
ap["host"] = ap.host.str.split(".").str[0]

STAGES = [
    ("Execution",   r"rundll32|powershell|wscript|cscript|cmd\.exe|regsvr32|mshta", "#2563eb"),
    ("Discovery",   r"whoami|systeminfo|tasklist|net1?\.exe|ipconfig|hostname|nltest|net view", "#0891b2"),
    ("Credential",  r"lsass|sekurlsa|mimikatz|procdump", "#7c3aed"),
    ("Lateral",     r"psexec|wmic|winrs|schtasks|admin\$", "#dc2626"),
    ("Collection",  r"rar\.exe|7z|zip|makecab|ftp", "#ea580c"),
]

rows = []
t0 = ap.ts.min()
for host, g in ap.groupby("host"):
    for name, pat, _ in STAGES:
        m = g[g.message.str.contains(pat, case=False, regex=True)]
        if len(m):
            rows.append({"host": host, "stage": name, "first": m.ts.min(),
                         "last": m.ts.max(), "events": len(m)})
ch = pd.DataFrame(rows)
ch["start_min"] = (ch["first"] - t0).dt.total_seconds() / 60
ch["end_min"] = (ch["last"] - t0).dt.total_seconds() / 60
ch.to_csv(os.path.join(R3, "apt29_day1_chain.csv"), index=False)

hosts = sorted(ch.host.unique())
fig, ax = plt.subplots(figsize=(10, 4.2))
for i, h in enumerate(hosts):
    sub = ch[ch.host == h]
    for _, r in sub.iterrows():
        c = dict((s[0], s[2]) for s in STAGES)[r.stage]
        ax.hlines(i, r.start_min, max(r.end_min, r.start_min + 0.6),
                  color=c, lw=9, alpha=.85, label=r.stage if (h == hosts[0]) else None)
ax.set_yticks(range(len(hosts))); ax.set_yticklabels(hosts, fontsize=9)
ax.set_xlabel("minutes from campaign start (2020-05-02 02:54 UTC)")
ax.set_title("APT29 Day1: reconstructed attack chain across 4 hosts", fontsize=10)
h_, l_ = ax.get_legend_handles_labels()
uniq = dict(zip(l_, h_)); ax.legend(uniq.values(), uniq.keys(), fontsize=8, loc="lower right")
ax.grid(alpha=.3, axis="x")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "apt29_chain_timeline.png"), dpi=160)
print("saved apt29_chain_timeline.png")
print(ch.sort_values(["host", "start_min"])[["host", "stage", "start_min", "end_min", "events"]].to_string(index=False))
