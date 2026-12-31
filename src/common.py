#!/usr/bin/env python3
"""LUCID 共享模块：特征工程 / 规则基线 / 评测工具

与 src/run_experiment.py 中的实现保持一致，供第二轮实验（exp2/exp3）复用，
以证几组实验在完全相同的特征定义下对比。
"""
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "corpus.csv"
RES2 = ROOT / "results2"

ATTACKS = ["brute_force", "web_sqli", "webshell", "privesc", "lateral", "c2"]
CLASSES = ["none"] + ATTACKS
CLS2ID = {c: i for i, c in enumerate(CLASSES)}

RE_IP = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
RE_NUM = re.compile(r"\b\d{2,}\b")
RE_HEX = re.compile(r"0x[0-9a-fA-F]+")
RE_PATH = re.compile(r"/[\w\.\-/]{3,}")

SQLI_TOK = ["union select", "sleep(", "information_schema", "or 1=1", "and 1=1", "%27", "' or ", "--"]
CMD_TOK = ["whoami", "cat /etc/passwd", "ls -la", "uname -a", "cmd.exe /c", "net user", "mimikatz"]

TEXT_FEATS = ["text_len", "entropy", "digit_ratio", "url_param_entropy", "url_path_depth",
              "has_sqli_token", "has_cmd_token", "has_shell_ext", "ua_is_script", "is_post",
              "resp_code", "resp_bytes", "dns_label_len", "dns_entropy",
              "is_psexesvc", "is_privileged", "is_new_template"]
CTX_FEATS = ["secs_since_prev_host", "count_same_ip_5m", "fail_count_same_ip_5m",
             "uniq_dst_5m", "same_dst_10m", "template_seen", "acct_fail_ratio", "hour"]
STRUCT_FEATS = ["event_id", "logon_type", "bytes_out", "bytes_in", "out_in_ratio",
                "dst_port", "is_private_src", "port_rarity"]
ALL_FEATS = TEXT_FEATS + CTX_FEATS + STRUCT_FEATS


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
    return hash(re.sub(r"\s+", " ", s).strip()) % (10 ** 8)


def to_int(v, default=-1):
    """健壮整数解析：变量归一化后字段可能变成占位符，不应崩溃"""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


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
    feats["resp_code"] = raw.map(lambda s: to_int(s.split('"')[2].strip().split(" ")[0])
                                 if s.count('"') >= 3 and s.split('"')[2].strip()[:1].isdigit() else -1)
    feats["resp_bytes"] = raw.map(lambda s: to_int(s.split('"')[2].strip().split(" ")[1])
                                  if s.count('"') >= 3 and len(s.split('"')[2].strip().split(" ")) > 1
                                  and s.split('"')[2].strip().split(" ")[1].isdigit() else -1)

    eid_map = {4624: 1, 4625: 2, 4688: 3, 4672: 4, 7045: 5, 5140: 6, 4648: 7, 22: 8, 4634: 9}
    feats["event_id"] = df["raw"].map(lambda s: eid_map.get(to_int(field(s, "EventID")), 0)
                                      if field(s, "EventID") else 0)
    feats["logon_type"] = df["raw"].map(lambda s: to_int(field(s, "LogonType")))
    feats["bytes_out"] = df["raw"].map(lambda s: to_int(field(s, "bytes_out")))
    feats["bytes_in"] = df["raw"].map(lambda s: to_int(field(s, "bytes_in")))
    feats["out_in_ratio"] = feats["bytes_out"] / feats["bytes_in"].clip(lower=1)
    feats["dst_port"] = df["raw"].map(lambda s: to_int(field(s, "dport")))
    feats["is_private_src"] = df["raw"].map(
        lambda s: int(bool(re.match(r"10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.",
                                    field(s, "src") or ""))))
    dns = df["raw"].map(lambda s: field(s, "QueryName") or "")
    feats["dns_label_len"] = dns.map(lambda s: len(s.split(".")[0]) if s else 0)
    feats["dns_entropy"] = dns.map(entropy)
    feats["is_psexesvc"] = low.map(lambda s: int("psexesvc" in s))
    feats["is_privileged"] = low.map(lambda s: int("sedebugprivilege" in s))

    df["src_ip"] = df["raw"].map(lambda s: RE_IP.search(s).group(0) if RE_IP.search(s) else "")
    is_fail = low.str.contains("failed password|authentication failure|check pass")
    secs = df["ts"].astype("int64") / 1e9
    feats["secs_since_prev_host"] = (
        df.groupby("host")["ts"].diff().dt.total_seconds().fillna(9999).clip(upper=9999))

    cnt_tpl = Counter()
    cnt_acct, fail_acct = Counter(), Counter()
    c_ip5, c_fail5, c_uniq_dst5, c_same_dst = [], [], [], []
    tmpl_rar, tmpl_new, acct_ratio = [], [], []
    win5 = defaultdict(list)
    dst_win = defaultdict(list)
    dst_cnt = defaultdict(list)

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

    cut0 = int(len(feats) * 0.7)
    port_freq = feats["dst_port"].iloc[:cut0].value_counts(normalize=True)
    feats["port_rarity"] = feats["dst_port"].map(port_freq).fillna(0)

    feats = feats.fillna(0).replace([np.inf, -np.inf], 0)
    return df, feats


RULE_PATTERNS = [
    (r"failed password|authentication failure", 0.35),
    (r"union select|information_schema|sleep\(|or 1=1|and 1=1|%27", 0.95),
    (r"sqlmap|nikto", 0.9),
    (r"\.php\?c=|cmd\.php", 0.9),
    (r"psexesvc", 0.95),
    (r'"eventid":5140', 0.7),
    (r"sedebugprivilege|setcbprivilege", 0.6),
    (r'"dport":4444', 0.85),
    (r"w3wp\.exe.*cmd\.exe", 0.9),
    (r"command=/bin/bash", 0.5),
    (r'"bytes_out":\d{6,}', 0.5),
]


def rule_score(df, feats):
    raw = df["raw"].str.lower()
    score = np.zeros(len(df))
    for pat, w in RULE_PATTERNS:
        hit = raw.str.contains(pat, regex=True, na=False).values
        score = np.maximum(score, np.where(hit, w, 0))
    score = np.maximum(score, np.where(feats["fail_count_same_ip_5m"].values >= 20, 0.95, 0))
    score = np.maximum(score, np.where(feats["fail_count_same_ip_5m"].values >= 8, 0.5, 0))
    return score


# 高精度规则 → 攻击类别归因（用于"按类别补位"路由）
PRECISE_RULES = [
    (r"\.php\?c=|cmd\.php|/upload\.php", "webshell"),
    (r"psexesvc", "lateral"),
    (r'"dport":4444', "c2"),
    (r"w3wp\.exe.*cmd\.exe|net user \w+ .*/add", "privesc"),
    (r"union select|information_schema|sleep\(", "web_sqli"),
]


def precise_rule_labels(df):
    """返回每条日志被高精度规则命中时归属的类别（无命中为 None）"""
    raw = df["raw"].str.lower()
    out = np.array([None] * len(df), dtype=object)
    for pat, cls in PRECISE_RULES:
        hit = raw.str.contains(pat, regex=True, na=False).values & (out == None)  # noqa: E711
        out[hit] = cls
    return out


def load_data():
    d = pd.read_csv(DATA)
    d["y"] = (d["attack_type"] != "none").astype(int)
    return build_features(d)
