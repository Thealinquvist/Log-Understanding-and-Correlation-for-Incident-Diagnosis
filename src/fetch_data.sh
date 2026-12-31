#!/usr/bin/env bash
# 拉取 LogHub 真实日志样本（公开数据集，无需认证）
set -e
BASE=https://raw.githubusercontent.com/logpai/loghub/master
DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DIR"
for f in Linux/Linux_2k.log Apache/Apache_2k.log Windows/Windows_2k.log; do
  out="$DIR/$(basename $f)"
  [ -s "$out" ] || curl -sfL "$BASE/$f" -o "$out"
  echo "ok $(basename $f) $(wc -l < "$out") lines"
done
