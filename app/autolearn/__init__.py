"""app.autolearn - 自动学习闭环的数据侧（D1 候选池 + D3 多通道检索/自动标注）。

模块划分
--------
- store：SQLite（WAL）候选池 / 新类登记 / 检索审计 / 下载资产元数据（D1 + D3 落库）；
- labeling：T1+T2 双模型共识自动标注（无人工，但必须过共识门）；
- retrieval：本地池 / HuggingFace / Openverse / Wikimedia 四通道检索与授权图片下载；
- config：configs/autolearn.yaml 加载。

产品约束（docs/52）
------------------
- 全程无人工确认，但**不是无校验**：未通过共识的预测绝不当成 ground truth；
- 'slow inference' 只作为采集触发，绝不作为标签来源；
- 只有 Openverse / Wikimedia 返回的、许可允许商业复用的图片才下载（assets 表可查）。

本包 __init__ 刻意不导入 labeling/retrieval（会拉起 numpy/onnx），
避免只做落库的调用方被迫加载推理依赖。
"""

from __future__ import annotations

__all__ = ["store", "labeling", "retrieval", "config"]
__version__ = "1.0.0"
