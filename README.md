# FIDLAr 洪涝缓解：部分复现与风险敏感损失实验

这是 AAAI 2025 论文 **FIDLAr: Forecast-Informed Deep Learning Architecture for Flood Mitigation** 的独立、教学用途部分复现实验。代码复用论文公开 WaLeF 数据的字段和 72 小时历史 / 24 小时预测设定，比较水位预测基线与阈值风险加权训练。它**不是**论文完整实现：没有重写 GTN、Flood Manager，也没有接入 HEC-RAS 或端到端闸泵优化。

## 论文与数据来源

- 论文：<https://doi.org/10.1609/aaai.v39i27.35059>
- 作者公开代码：<https://github.com/JimengShi/FIDLAR>
- 本实验使用的原始 WaLeF CSV：<https://raw.githubusercontent.com/JimengShi/FIDLAR/main/data/Merged-update_hourly.csv>
- CCF 推荐国际学术会议和期刊目录：<https://www.ccf.org.cn/Academic_Evaluation/By_category/2022-12-02/780280.shtml>

原作者仓库未提供明确的数据再分发许可信息，因此本仓库不包含原始 CSV。运行程序时会从作者公开仓库下载数据到被 Git 忽略的 `data/` 目录。

## 环境与运行

Python 3.10 或更新版本；项目依赖见 `requirements.txt`。

```powershell
python -m pip install -r requirements.txt
python run_reproduction.py
```

默认配置使用随机种子 42、12 个训练轮次、批大小 256；命令行可通过 `--epochs`、`--batch-size`、`--threshold-weight` 和 `--seed` 调整。程序只在 CPU 上运行。输出 `results/metrics.json`、`results/metrics.csv` 和两张 PNG 图。已保存的实验结果可直接查看；重跑会更新这些结果文件。

运行测试：

```powershell
python -m unittest discover -s tests -v
```

## 方法概要

每个样本以 72 小时的 16 个历史字段为输入，并拼接未来 24 小时已知降雨、潮位、闸门及水泵协变量，预测四个站点的未来水位。窗口按小时序列先后切分为训练、验证和测试；任何跨越切分边界的窗口均被排除。特征缩放参数只由训练时段拟合。

对比模型为：

1. **Persistence**：将最后观测到的水位延续 24 小时。
2. **MLP-MSE**：两层全连接网络，以标准均方误差训练。
3. **MLP-Flood-weighted**：相同网络和训练配置；当真实水位超过论文采用的 3.5 英尺上限时，提高对应训练误差权重。默认权重系数为 10。

这项改进针对稀有洪峰点增加训练关注度，可能提高阈值召回率，但不保证降低总体误差，也可能带来更多误报。

## 本次运行结果

本机 CPU、12 轮、随机种子 42。表中 MAE/RMSE 单位为英尺；阈值指标将所有测试窗口、四个站点及 24 个预测步的水位点合并计算。

| 模型 | MAE | RMSE | 洪水点召回率 | 洪水点精确率 | F1 |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.9035 | 1.1155 | 0.1954 | 0.1587 | 0.1751 |
| MLP-MSE | 0.1385 | 0.1752 | 0.4476 | 0.8798 | 0.5933 |
| MLP-Flood-weighted | 0.1392 | 0.1766 | 0.6725 | 0.7681 | 0.7171 |

阈值加权版相对普通 MLP 将洪水点召回率提高约 22.5 个百分点、F1 提高约 0.124；MAE 增加约 0.0007 英尺，精确率下降约 0.112。测试窗口每 6 小时滑动一次，彼此重叠；洪水点数量是窗口级重复计数，不代表互相独立的洪灾事件。结果只说明本次固定设置下的模型差异，不足以推断实际防洪效益。

## 复现边界与局限

- 本实验复现的是输入窗口、水位预测任务和评估流程的一个简化子集；MLP 不是论文 GTN，结果不能与论文报告的完整 GTN 指标等同。
- 论文的核心贡献还包括可微 Flood Evaluator 与 Flood Manager 的梯度式联动控制。本项目没有训练控制器，也没有模拟闸门操作的水动力后果。
- 为与作者预处理保持一致，缺失数值以 0 填充；这可能引入偏差。未来工作应评估缺失掩码、不同窗口步长、多个随机种子及事件级测试。
- 3.5 英尺阈值只按论文设定作算法实验，并非当地实时告警标准或工程控制建议。

## 作业附件

- `agent_conversation_log.md`：相关用户要求与 AI 辅助环节的记录摘要，不是逐字导出的聊天记录。
- `workflow/flood-report-reproduction/SKILL.md`：本项目自建的复现实验工作流说明。
- `tests/`：窗口构造和边界情况的单元测试。
- `results/`：指标表、运行参数和可视化。

该仓库只包含代码、文档和本次实验结果，不包含 Word 报告或个人学号。Word 报告将引用此仓库链接。
