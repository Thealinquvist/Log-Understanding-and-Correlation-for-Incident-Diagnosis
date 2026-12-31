#!/usr/bin/env python3
"""LUCID 前期可行性实验 —— 语料生成 v2

v2 相对 v1 的关键修正（为了让实验具备说服力）：
  1) 攻击分散到全天三个时段（早/中/晚），保证测试集六类攻击都有样本
  2) 攻击源 IP 按 campaign 轮换，避免"单一固定 IP"成为捷径特征
  3) 注入"良性相似行为"（合法 sudo、合法服务安装、合法大流量出网、健康检查 curl、
     内网少量失败登录）——这是关键词规则误报的真实来源，也是模型必须靠上下文才能区分的原因
  4) 正常流量带小时权重，模拟业务高峰

输出：data/corpus.csv（逐行带 attack_type / event_id 真值）
"""
import random
from datetime import datetime, timedelta
from pathlib import Path
import csv

random.seed(42)
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "corpus.csv"

BASE = datetime(2027, 1, 12, 0, 0, 0)
SPAN_MIN = 24 * 60
ATK_IPS = ["45.13.201.77", "103.75.190.14", "91.219.236.88"]
C2_IP = "185.243.18.9"
C2_DOMAIN = "cdn-update-node.net"
BACKUP_IP = "203.0.113.42"
HOSTS = ["web-01", "db-02", "win-01"]
INTERNAL = [f"10.0.{a}.{b}" for a in (3, 4) for b in range(2, 60)]
USERS = ["deploy", "root", "www", "dbadmin", "ops", "ubuntu", "backup"]
UA_BROWSER = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15",
]

rows = []


def add(ts, host, source, raw, attack="none", evt=""):
    rows.append([ts, host, source, raw, attack, evt])


def rtime(minute=None):
    if minute is None:
        # 业务高峰：9-18 点权重更高
        while True:
            m = random.randint(0, SPAN_MIN - 1)
            h = m // 60
            w = 1.0 if 9 <= h < 19 else 0.35
            if random.random() < w:
                break
        minute = m
    return BASE + timedelta(minutes=minute, seconds=random.randint(0, 59))


def load_real_noise(n=180):
    p = RAW / "Linux_2k.log"
    if not p.exists():
        return []
    lines = []
    with open(p, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if "authentication failure" in ln or "check pass; user unknown" in ln:
                lines.append(ln)
    random.shuffle(lines)
    return lines[:n]


# ==================== 正常业务流量 ====================
def gen_normal(n):
    for _ in range(n):
        ts = rtime()
        src = random.choices(["syslog", "nginx", "winevent", "firewall"], weights=[45, 30, 15, 10])[0]
        host = "web-01" if src == "nginx" else random.choice(HOSTS)

        if src == "syslog":
            kind = random.choices(
                ["session_open", "cron", "systemd", "kernel", "sudo_ok"], weights=[30, 30, 25, 8, 7])[0]
            u = random.choice(USERS[:-1])
            ip = random.choice(INTERNAL)
            if kind == "session_open":
                raw = (f"Jan 12 {ts:%H:%M:%S} {host} sshd[{random.randint(1000,30000)}]: "
                       f"Accepted password for {u} from {ip} port {random.randint(40000,60000)} ssh2")
            elif kind == "cron":
                raw = (f"Jan 12 {ts:%H:%M:%S} {host} CRON[{random.randint(1000,30000)}]: "
                       f"(root) CMD (/usr/lib/php/sessionclean)")
            elif kind == "systemd":
                raw = (f"Jan 12 {ts:%H:%M:%S} {host} systemd[1]: Started Session "
                       f"{random.randint(100,9999)} of user {u}.")
            elif kind == "kernel":
                raw = (f"Jan 12 {ts:%H:%M:%S} {host} kernel: [{random.randint(100,99999)}.{random.randint(0,999999)}] "
                       f"TCP: request_sock_TCP: Possible SYN flooding on port 80. Sending cookies.")
            else:
                raw = (f"Jan 12 {ts:%H:%M:%S} {host} sudo:   {u} : TTY=pts/{random.randint(0,3)} ; "
                       f"PWD=/home/{u} ; USER=root ; COMMAND=/usr/bin/apt update")

        elif src == "nginx":
            path = random.choices(
                ["/", "/index.php", "/api/v1/items?page=2", "/static/app.js", "/static/main.css",
                 "/api/v1/order?id=1024", "/health", "/product.php?id=1024"], weights=[15, 18, 20, 15, 10, 14, 5, 3])[0]
            method = "POST" if random.random() < 0.12 else "GET"
            code = random.choices([200, 200, 200, 304, 404, 401], weights=[60, 20, 10, 6, 3, 1])[0]
            size = random.randint(200, 40000)
            ua = random.choice(UA_BROWSER) if random.random() > 0.06 else "curl/7.68"
            raw = (f'{random.choice(INTERNAL)} - - [12/Jan/2027:{ts:%H:%M:%S} +0800] '
                   f'"{method} {path} HTTP/1.1" {code} {size} "-" "{ua}"')

        elif src == "winevent":
            eid = random.choices([4624, 4634, 4688, 4672, 7045], weights=[40, 35, 12, 8, 5])[0]
            u = random.choice(["svc_backup", "administrator", "ops", "SYSTEM"])
            ip = random.choice(INTERNAL)
            if eid == 4624:
                raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"{host}","EventID":4624,'
                       f'"TargetUserName":"{u}","LogonType":{random.choice([2,3,3,10])},'
                       f'"IpAddress":"{ip}","Image":"C:\\\\Windows\\\\System32\\\\lsass.exe"}}')
            elif eid == 4634:
                raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"{host}","EventID":4634,'
                       f'"TargetUserName":"{u}","LogonType":3}}')
            elif eid == 4688:
                img = random.choice(["chrome.exe", "svchost.exe", "notepad.exe", "taskhostw.exe", "powershell.exe"])
                raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"{host}","EventID":4688,'
                       f'"ParentImage":"C:\\\\Windows\\\\explorer.exe",'
                       f'"Image":"C:\\\\Program Files\\\\{img}","CommandLine":"{img} --start"}}')
            elif eid == 4672:
                raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"{host}","EventID":4672,'
                       f'"TargetUserName":"{u}","PrivilegeList":"SeAssignPrimaryTokenPrivilege"}}')
            else:  # 合法服务安装（补丁推送、杀软升级）——这是 7045 规则的天然误报源
                svc = random.choice(["WinDefend", "SvcHostSplit", "NvStreamSvc", "MpKslDrv"])
                raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"{host}","EventID":7045,'
                       f'"ServiceName":"{svc}","ImagePath":"C:\\\\Program Files\\\\{svc}\\\\{svc}.exe",'
                       f'"StartType":"auto"}}')

        else:  # firewall
            dst = random.choice(INTERNAL)
            port = random.choices([80, 443, 22, 3306, 53, 8080], weights=[30, 40, 10, 10, 5, 5])[0]
            act = random.choices(["ALLOW", "DENY"], weights=[90, 10])[0]
            raw = (f'{{"ts":"2027-01-12T{ts:%H:%M:%S}","src":"{random.choice(INTERNAL)}",'
                   f'"dst":"{dst}","dport":{port},"proto":"TCP","action":"{act}",'
                   f'"bytes_out":{random.randint(200,180000)},"bytes_in":{random.randint(100,50000)},'
                   f'"alert":"none"}}')

        add(ts, host, src, raw)

    # ---- 良性相似行为（关键：制造规则误报压力） ----
    # 1) 运维夜间合法 sudo 到 root（会命中 COMMAND=/bin/bash 规则）
    for _ in range(25):
        ts = rtime(minute=random.randint(120, 400))
        raw = (f"Jan 12 {ts:%H:%M:%S} web-01 sudo:   ops : TTY=pts/0 ; PWD=/home/ops ; "
               f"USER=root ; COMMAND=/bin/bash")
        add(ts, "web-01", "syslog", raw)

    # 2) 内网少量失败登录后成功（会命中"失败次数"规则，但实际是密码输错）
    for _ in range(12):
        ts = rtime()
        ip = random.choice(INTERNAL)
        for k in range(random.randint(3, 7)):
            ts += timedelta(seconds=random.randint(8, 25))
            raw = (f"Jan 12 {ts:%H:%M:%S} db-02 sshd[{random.randint(1000,30000)}]: "
                   f"Failed password for ops from {ip} port {random.randint(40000,60000)} ssh2")
            add(ts, "db-02", "syslog", raw)
        ts += timedelta(seconds=15)
        raw = (f"Jan 12 {ts:%H:%M:%S} db-02 sshd[{random.randint(1000,30000)}]: "
               f"Accepted password for ops from {ip} port {random.randint(40000,60000)} ssh2")
        add(ts, "db-02", "syslog", raw)

    # 3) 合法大流量出网（数据库备份到异地，会命中"出流量突增"规则）
    for _ in range(45):
        ts = rtime(minute=random.randint(60, 200))
        raw = (f'{{"ts":"2027-01-12T{ts:%H:%M:%S}","src":"10.0.4.22","dst":"{BACKUP_IP}",'
               f'"dport":8443,"proto":"TCP","action":"ALLOW","bytes_out":{random.randint(300000,2500000)},'
               f'"bytes_in":{random.randint(1000,9000)},"alert":"none"}}')
        add(ts, "db-02", "firewall", raw)

    # 4) 健康检查 curl 请求（会命中"脚本UA"规则）
    for _ in range(60):
        ts = rtime()
        raw = (f'{random.choice(INTERNAL)} - - [12/Jan/2027:{ts:%H:%M:%S} +0800] '
               f'"GET /health HTTP/1.1" 200 2 "-" "curl/7.68"')
        add(ts, "web-01", "nginx", raw)

    # 6) 授权渗透测试窗口（合法行为，但与真实攻击在日志层面几乎同形）
    #    这是本项目最核心的难点：合规扫描 vs 恶意攻击，单看日志文本无法区分
    ts = t_at(1300)
    pt_ip = "10.0.3.19"
    for i in range(45):  # 内网端口扫描（合法资产测绘）
        ts += timedelta(seconds=random.randint(1, 4))
        raw = (f'{{"ts":"2027-01-12T{ts:%H:%M:%S}","src":"{pt_ip}",'
               f'"dst":"10.0.{random.choice([3,4])}.{random.randint(2,59)}",'
               f'"dport":{random.choice([21,22,23,80,135,443,445,1433,3306,3389,8080])},'
               f'"proto":"TCP","action":"DENY","bytes_out":64,"bytes_in":0,"alert":"none"}}')
        add(ts, "web-01", "firewall", raw)
    ts = t_at(1310)
    for i in range(28):  # 授权漏扫（与 sqlmap 特征一致）
        ts += timedelta(seconds=random.randint(3, 10))
        p = random.choice(SQLI)
        raw = (f'{pt_ip} - - [12/Jan/2027:{ts:%H:%M:%S} +0800] "GET {p} HTTP/1.1" 403 189 "-" "sqlmap/1.7.2"')
        add(ts, "web-01", "nginx", raw)
    ts = t_at(1330)
    for i in range(10):  # 合规弱口令核查（与爆破同形）
        ts += timedelta(seconds=random.randint(5, 20))
        raw = (f"Jan 12 {ts:%H:%M:%S} web-01 sshd[{random.randint(1000,30000)}]: "
               f"Failed password for invalid user admin from {pt_ip} port {random.randint(40000,60000)} ssh2")
        add(ts, "web-01", "syslog", raw)

    # 5) 真实 LogHub 噪声（真实未归属攻击，属标签噪声，制造不可消除的误报）
    for ln in load_real_noise(180):
        add(rtime(), "web-01", "syslog", ln)


# ==================== 六类攻击 ====================
def t_at(minute, sec=0):
    return BASE + timedelta(minutes=minute, seconds=sec)


def gen_bruteforce(eid, start):
    ips = random.choice(ATK_IPS)
    ts = t_at(start)
    for i in range(100):
        ts += timedelta(seconds=random.randint(1, 3))
        u = random.choice(["admin", "test", "oracle", "postgres", "deploy"])
        raw = (f"Jan 12 {ts:%H:%M:%S} web-01 sshd[{random.randint(1000,30000)}]: "
               f"Failed password for invalid user {u} from {ips} port {random.randint(40000,60000)} ssh2")
        add(ts, "web-01", "syslog", raw, "brute_force", eid)
    ts += timedelta(seconds=45)
    raw = (f"Jan 12 {ts:%H:%M:%S} web-01 sshd[{random.randint(1000,30000)}]: "
           f"Accepted password for deploy from {ips} port {random.randint(40000,60000)} ssh2")
    add(ts, "web-01", "syslog", raw, "brute_force", eid)


SQLI = [
    "/product.php?id=1%27%20AND%20(SELECT%20SLEEP(5))--",
    "/product.php?id=1%20UNION%20SELECT%20username,password%20FROM%20users--",
    "/product.php?id=1%27%20AND%201=1--",
    "/search.php?q=1%27%20OR%20%271%27=%271",
    "/product.php?id=-1%20UNION%20ALL%20SELECT%20table_name%20FROM%20information_schema.tables",
]


def gen_sqli(eid, start):
    ip = random.choice(ATK_IPS)
    ts = t_at(start)
    for i in range(70):
        ts += timedelta(seconds=random.randint(2, 9))
        p = random.choice(SQLI)
        raw = (f'{ip} - - [12/Jan/2027:{ts:%H:%M:%S} +0800] "GET {p} HTTP/1.1" 200 512 "-" "sqlmap/1.7.2"')
        add(ts, "web-01", "nginx", raw, "web_sqli", eid)


def gen_webshell(eid, start):
    ip = random.choice(ATK_IPS)
    ts = t_at(start)
    raw = (f'{ip} - - [12/Jan/2027:{ts:%H:%M:%S} +0800] "POST /upload.php HTTP/1.1" 200 89 "-" "python-requests/2.28"')
    add(ts, "web-01", "nginx", raw, "webshell", eid)
    for i in range(25):
        ts += timedelta(seconds=random.randint(5, 40))
        c = random.choice(["id", "whoami", "ls -la /var/www", "cat /etc/passwd", "uname -a"])
        raw = (f'{ip} - - [12/Jan/2027:{ts:%H:%M:%S} +0800] "GET /upload/cmd.php?c={c} HTTP/1.1" '
               f'200 {random.randint(80,400)} "-" "curl/7.68"')
        add(ts, "web-01", "nginx", raw, "webshell", eid)


def gen_privesc(eid, start):
    ts = t_at(start)
    for i in range(7):
        ts += timedelta(seconds=random.randint(15, 40))
        raw = (f"Jan 12 {ts:%H:%M:%S} web-01 sudo:   deploy : TTY=pts/1 ; PWD=/var/www ; "
               f"USER=root ; COMMAND=/bin/bash")
        add(ts, "web-01", "syslog", raw, "privesc", eid)
    ts += timedelta(seconds=20)
    raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"win-01","EventID":4688,'
           f'"ParentImage":"C:\\\\Windows\\\\System32\\\\inetsrv\\\\w3wp.exe",'
           f'"Image":"C:\\\\Windows\\\\System32\\\\cmd.exe","CommandLine":"cmd.exe /c whoami"}}')
    add(ts, "win-01", "winevent", raw, "privesc", eid)
    for i in range(4):
        ts += timedelta(seconds=random.randint(10, 30))
        raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"win-01","EventID":4672,'
               f'"TargetUserName":"administrator","PrivilegeList":"SeDebugPrivilege,SeTcbPrivilege"}}')
        add(ts, "win-01", "winevent", raw, "privesc", eid)
    ts += timedelta(seconds=25)
    raw = (f"Jan 12 {ts:%H:%M:%S} db-02 sudo:   deploy : TTY=pts/2 ; PWD=/root ; "
           f"USER=root ; COMMAND=/usr/bin/passwd")
    add(ts, "db-02", "syslog", raw, "privesc", eid)
    ts += timedelta(seconds=20)
    raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"win-01","EventID":4688,'
           f'"ParentImage":"C:\\\\Windows\\\\System32\\\\cmd.exe",'
           f'"Image":"C:\\\\Windows\\\\System32\\\\net.exe","CommandLine":"net user hacker P@ss /add"}}')
    add(ts, "win-01", "winevent", raw, "privesc", eid)


def gen_lateral(eid, start):
    ts = t_at(start)
    # 内网探测（横向前奏）
    for i in range(30):
        ts += timedelta(seconds=random.randint(1, 3))
        raw = (f'{{"ts":"2027-01-12T{ts:%H:%M:%S}","src":"10.0.3.21",'
               f'"dst":"10.0.4.{random.randint(2,59)}","dport":{random.choice([445,135,3389,22])},'
               f'"proto":"TCP","action":"DENY","bytes_out":64,"bytes_in":0,"alert":"none"}}')
        add(ts, "web-01", "firewall", raw, "lateral", eid)
    raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"db-02","EventID":4624,'
           f'"TargetUserName":"administrator","LogonType":3,"IpAddress":"10.0.3.21",'
           f'"Image":"C:\\\\Windows\\\\System32\\\\lsass.exe"}}')
    add(ts, "db-02", "winevent", raw, "lateral", eid)
    for i in range(6):
        ts += timedelta(seconds=random.randint(20, 60))
        raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"db-02","EventID":5140,'
               f'"ShareName":"\\\\\\\\*\\\\ADMIN$","SubjectUserName":"administrator","IpAddress":"10.0.3.21"}}')
        add(ts, "db-02", "winevent", raw, "lateral", eid)
    ts += timedelta(seconds=30)
    raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"db-02","EventID":7045,'
           f'"ServiceName":"PSEXESVC","ImagePath":"C:\\\\Windows\\\\PSEXESVC.exe","StartType":"demand"}}')
    add(ts, "db-02", "winevent", raw, "lateral", eid)
    ts += timedelta(seconds=15)
    raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"db-02","EventID":4648,'
           f'"TargetUserName":"administrator","TargetServerName":"db-02","ProcessName":"PSEXESVC.exe"}}')
    add(ts, "db-02", "winevent", raw, "lateral", eid)


def gen_c2(eid, start):
    ts = t_at(start)
    for i in range(30):
        ts += timedelta(seconds=60)
        sub = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=28))
        raw = (f'{{"Time":"2027-01-12T{ts:%H:%M:%S}","Host":"db-02","EventID":22,'
               f'"QueryName":"{sub}.{C2_DOMAIN}","QueryStatus":0,'
               f'"Image":"C:\\\\Windows\\\\System32\\\\svchost.exe"}}')
        add(ts, "db-02", "winevent", raw, "c2", eid)
    ts = t_at(start + 12)
    for i in range(20):
        ts += timedelta(seconds=random.randint(55, 65))
        raw = (f'{{"ts":"2027-01-12T{ts:%H:%M:%S}","src":"10.0.4.22","dst":"{C2_IP}","dport":4444,'
               f'"proto":"TCP","action":"ALLOW","bytes_out":{random.randint(60000,2000000)},'
               f'"bytes_in":{random.randint(100,900)},"alert":"ET MALWARE Possible Cobalt Strike Beacon"}}')
        add(ts, "db-02", "firewall", raw, "c2", eid)


def gen_attacks():
    """每个攻击类型 3 个 campaign，分别落在早/中/晚三段，保证测试集覆盖全部类别"""
    fns = [("brute_force", gen_bruteforce), ("web_sqli", gen_sqli), ("webshell", gen_webshell),
           ("privesc", gen_privesc), ("lateral", gen_lateral), ("c2", gen_c2)]
    waves = [60, 470, 1095]   # 三段起点
    n = 0
    for ti, (name, fn) in enumerate(fns):
        for w, base_min in enumerate(waves):
            n += 1
            fn(f"{name.upper()}-{w+1:02d}", base_min + ti * 22)


def main():
    gen_normal(19000)
    gen_attacks()
    rows.sort(key=lambda r: r[0])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ts", "host", "source", "raw", "attack_type", "event_id"])
        for r in rows:
            w.writerow([r[0].strftime("%Y-%m-%d %H:%M:%S"), r[1], r[2], r[3], r[4], r[5]])

    mal = sum(1 for r in rows if r[4] != "none")
    print(f"总条数: {len(rows)}  恶意: {mal} ({mal/len(rows)*100:.2f}%)  正常: {len(rows)-mal}")
    # 各时段分布，确认测试段有六类
    cut = int(len(rows) * 0.7)
    cut_ts = sorted(r[0] for r in rows)[cut]
    from collections import Counter
    tr = Counter(r[4] for r in rows[:cut] if r[4] != "none")
    te = Counter(r[4] for r in rows[cut:] if r[4] != "none")
    print(f"时间切分点: {cut_ts}")
    print(f"{'类别':<14}{'训练段':>8}{'测试段':>8}")
    for k in ["brute_force", "web_sqli", "webshell", "privesc", "lateral", "c2"]:
        print(f"{k:<14}{tr[k]:>8}{te[k]:>8}")
    print(f"输出: {OUT}")


if __name__ == "__main__":
    main()
