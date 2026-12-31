# LUCID — Log Understanding and Correlation for Incident Diagnosis

基于大模型的安全日志智能研判与攻击溯源系统 · 前期可行性实验

## 这个仓库是什么

立项前的一次**可行性验证实验**：用规则 / 有监督模型 / 无监督模型 / 融合四类方案，在带真值的安全日志上做对照，回答"这套组合到底能不能用"。

完整报告见 [results/REPORT.md](results/REPORT.md)。

## 主要结论（详见报告）

| 方案 | 精确率 | 召回率 | F1 |
|---|---|---|---|
| 纯规则 | 0.433 | 0.717 | 0.540 |
| LightGBM | 0.813 | 0.857 | **0.834** |
| 孤立森林（零标注） | 0.225 | 0.563 | 0.322 |
| 并集融合 | 0.466 | 0.940 | 0.623 |
| 加权融合 | 0.803 | 0.853 | 0.827 |

- 有监督模型较纯规则 F1 提升 **54%**
- **简单并集融合会使 F1 下降 0.211** —— 融合必须按类别补位，不能全局混合
- 保留 **10%** 日志音量即可召回全部恶意日志
- 提权类（14 样本）F1 = 0 —— 低频高危类别必须靠规则兜底

## 复现

```bash
bash src/fetch_data.sh
python3 src/gen_corpus.py
python3 src/run_experiment.py
```

CPU 即可，全程约 3 分钟，无需 GPU。

## 目录

```
src/gen_corpus.py        语料生成（真实噪声 + 标准格式合成 + 6 类攻击注入 + 硬负样本）
src/run_experiment.py    特征工程 + 五组对照 + 评测 + 出图
src/fetch_data.sh        拉取 LogHub 真实日志样本
results/REPORT.md        实验报告
results/*.csv            指标明细
results/figures/*.png    图表
```

## 声明

语料为**半合成**（真实噪声 + 按标准格式合成的流量 + 注入攻击），用于验证方法的相对增益与趋势，不代表真实企业流量下的绝对效果。数据源为公开的 [LogHub](https://github.com/logpai/loghub)。
