# LUCID — Log Understanding and Correlation for Incident Diagnosis

基于大模型的安全日志智能研判与攻击溯源系统 · 前期可行性验证

## 这个仓库是什么

立项前的两轮**可行性验证实验**。目标不是"跑通一个 demo"，而是用带真值的日志回答三个问题：
这套组合能不能用、各部件到底谁在起作用、脆弱点在哪。

- 第一轮：五组对照（规则 / 有监督 / 无监督 / 并集融合 / 加权融合）→ [results/REPORT.md](results/REPORT.md)
- 第二轮：12 组消融与边界实验（模型矩阵 / 混合 / 跨源 / 分流 / 抗扰动 / 事件拼接 / 证据必要性）→ [results2/REPORT2.md](results2/REPORT2.md)

## 关键结论

| 结论 | 数据 |
|---|---|
| 文本表示强于手工特征工程 | PR-AUC **0.940**（TF-IDF 字符 n-gram）vs 0.727（33 维手工特征） |
| 关键词规则误报结构性偏高 | PR-AUC 0.654，精确率 0.433 |
| 特征拼接有害 | 0.940 → 0.764（拼接后单调下降） |
| 跨源时两种表示互补 | 留出 Windows 事件：文本 0.166 / 数值 0.410 |
| 变量归一化消除扰动 | 归一化前后 PR-AUC 均为 0.810（逐位一致） |
| 三级分流可零漏报 | 直出 5% + 深挖 2% + 丢弃段补召回 → 漏报 0，人工复核约 16% |
| 纯时间窗口拼接会过度合并 | 30 分钟窗口把 4 个独立事件并成 1 个（纯度 1.000→0.842） |

## 真实数据验证（第三轮，Mordor）

354,229 条真实 Windows 事件 / 7 个 Mimikatz 变种 / 正例 20 条，7 折留一跨 campaign：

| 方法 | 遮蔽工具名 | Recall@100 | 捞全所需复盘量 |
|---|---|---|---|
| 关键词规则 | 否 | 0.571 | 20.4% |
| 关键词规则 | 是 | 0.048 | 60.4% |
| **LUCID 模型** | 否 | 0.143 | 5.1% |
| **LUCID 模型** | **是** | **0.543** | **2.6%** |

抹掉工具名后规则崩 91%，模型反而升 280%——模型学的是"稀有进程访问 lsass"这个行为模式，规则只认名字。详见 [results3/REPORT3.md](results3/REPORT3.md)。

## 复现

```bash
bash src/fetch_data.sh
python3 src/gen_corpus.py
python3 src/run_experiment.py        # 第一轮
python3 src/exp2_models_v3.py        # 第二轮 A
python3 src/exp2b_hybrid.py          # 第二轮 B
python3 src/exp2c_representation.py  # 第二轮 C
python3 src/exp3_event.py            # 第二轮 D
python3 src/mordor_parse.py          # 真实数据解析（30 个 Mordor 包 → 115 万条）
python3 src/exp3_real.py             # 第三轮：表1 + 遮蔽消融
python3 src/exp3_plots.py            # 第三轮：图 + APT29 攻击链
```

CPU 单机全程约 12 分钟，无需 GPU。

## 目录

```
src/common.py                共享特征工程 / 规则基线 / 评测口径
src/gen_corpus.py            语料生成（真实噪声 + 标准格式合成 + 6 类攻击 + 硬负样本）
src/run_experiment.py        第一轮：五组对照
src/exp2_models_v3.py        模型矩阵 / 按类别补位 / 三档分流 / 跨源 / 抗扰动
src/exp2b_hybrid.py          混合模型与数值块权重
src/exp2c_representation.py  文本 vs 数值的跨源稳定性
src/exp3_event.py            事件拼接 / 证据必要性 / 归一化稳定性
results/  results2/          指标明细、图表与报告
```

## 声明

语料为**半合成**（真实噪声 + 按标准格式合成的流量 + 注入攻击），用于验证方法的相对增益与趋势，
不代表真实企业流量下的绝对效果。真实数据源为公开的 [LogHub](https://github.com/logpai/loghub)。
