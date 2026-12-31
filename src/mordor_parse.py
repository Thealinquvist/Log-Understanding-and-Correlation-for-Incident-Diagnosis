#!/usr/bin/env python3
"""Mordor 真实遥测统一解析器。

三类 schema → 统一列：
  A) Azure Sentinel 风格：*TimeCreated/@timestamp/TimeGenerated + Message + EventID + Hostname/Computer
  B) apt29 manual 风格：EventTime + Message + port（字段名不同，语义相近）
  C) Zeek TSV：网络日志，epoch 秒时间戳

输出 data/mordor/parsed.csv.gz，列：
  ts, host, family, event_id, channel, provider, message, campaign, tactic, source_file
"""
import zipfile, json, csv, gzip, os, sys, re, collections

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(BASE, "data", "mordor")
OUT = os.path.join(IN, "parsed.csv.gz")

TS_KEYS = ["@timestamp", "TimeCreated", "TimeGenerated", "EventTime", "ts"]
HOST_KEYS = ["Hostname", "Computer", "host", "hostname"]
EID_KEYS = ["EventID", "event_id", "EventCode", "id.resp_h"]


def norm_ts(v):
    """统一成 ISO 字符串（Zeek 是 epoch 浮点）。"""
    if v is None:
        return ""
    s = str(v).strip()
    if re.fullmatch(r"\d{10}(\.\d+)?", s):
        import datetime
        return datetime.datetime.utcfromtimestamp(float(s)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return s


def family_of(fname):
    """从文件名推断：哪个 campaign / 哪类日志源。"""
    b = fname
    m = re.search(r"(LSASS_campaign_\d+)", b)
    if m:
        tool = re.search(r"campaign_\d+_(metasploit|procdump|comsvcs|out-minidump|sharpdump|outflank)[_-]?(\w*)", b)
        return m.group(1), (tool.group(0) if tool else "")
    m = re.search(r"apt29_day(\d)", b)
    if m:
        return f"apt29_day{m.group(1)}", "apt29"
    if "Log4Shell" in b or "log4shell" in b:
        return "Log4Shell", "log4shell"
    return "unknown", ""


def parse_json_line(d):
    """抽通用字段。"""
    ts = ""
    for k in TS_KEYS:
        if d.get(k):
            ts = norm_ts(d[k]); break
    host = ""
    for k in HOST_KEYS:
        if d.get(k):
            host = str(d[k]); break
    eid = ""
    for k in ["EventID", "event_id", "EventCode"]:
        if d.get(k) not in (None, ""):
            eid = str(d[k]); break
    msg = str(d.get("Message") or d.get("message") or d.get("EventData") or "")
    chan = str(d.get("Channel") or d.get("channel") or "")
    prov = str(d.get("Provider") or d.get("SourceName") or d.get("Source") or "")
    return ts, host, eid, chan, prov, msg


def main():
    files = sorted(f for f in os.listdir(IN) if f.endswith(".zip"))
    total = 0
    per_file = {}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with gzip.open(OUT, "wt", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["ts", "host", "event_id", "channel", "provider", "message", "campaign", "technique", "source_file"])
        for f in files:
            camp, tech = family_of(f)
            z = zipfile.ZipFile(os.path.join(IN, f))
            n0 = 0
            for name in z.namelist():
                if name.endswith("analyzer.log"):
                    continue
                with z.open(name) as fh:
                    first = fh.readline().decode("utf-8", "ignore")
                    is_zeek = first.startswith("#separator")
                    if is_zeek:
                        # Zeek TSV：字段名在 #fields 行
                        fields = None
                        for line in fh:
                            s = line.decode("utf-8", "ignore")
                            if s.startswith("#fields"):
                                fields = s.rstrip("\n").split("\t")[1:]
                            elif s.startswith("#"):
                                continue
                            elif fields and s.strip():
                                v = s.rstrip("\n").split("\t")
                                d = dict(zip(fields, v))
                                ts = norm_ts(d.get("ts", ""))
                                host = d.get("id.orig_h", "")
                                msg = " ".join(f"{k}={d[k]}" for k in fields if k not in ("ts",) and d.get(k, "-") not in ("-", ""))
                                w.writerow([ts, host, "", name, "zeek", msg[:1200], camp, tech, f])
                                n0 += 1
                    else:
                        for line in [first] + fh.readlines():
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                d = json.loads(line)
                            except Exception:
                                continue
                            ts, host, eid, chan, prov, msg = parse_json_line(d)
                            w.writerow([ts, host, eid, chan, prov, msg[:1200], camp, tech, f])
                            n0 += 1
            per_file[f] = n0
            total += n0
            print(f"  {n0:>8,}  {f[:72]}", flush=True)
    print(f"\n合计 {total:,} 条 → {OUT}")
    size = os.path.getsize(OUT) / 1024 / 1024
    print(f"输出体积 {size:.1f} MB")
    return per_file


if __name__ == "__main__":
    main()
