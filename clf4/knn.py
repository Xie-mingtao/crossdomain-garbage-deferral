"""clf4.knn - 画像嵌入库与 k 近邻分类器（第二条证据通道）。

动机（2026-10-06，D-21）
----------------------
单头 softmax 分类器在**分布外真实照片**上会过度自信或过度弃权（用户实测：
不锈钢盆这类未见过的新图，四分类头 conf4 只有 0.54，被阈值判为"待人工补充"）。
嵌入空间的 k 近邻分类器不需要重新训练即可显著提升"没见过的新图"的可分性，
且它是**可解释**的：结论可回显"与库中哪张已标注图最像、余弦相似度多少"。

与原型记忆的区别
----------------
- ``app.review_store`` 的原型记忆只存**人工确认过**的样本（少而精，用于闭环纠正）；
- 本模块的嵌入库存**训练集全体样本**（多而全，用于一般性识别）。
两者共用同一套余弦口径，但用途、规模与阈值都不同，互不覆盖。

存储
----
``.npz``：``emb`` float16 (N,1536) 已 L2 归一化 / ``label`` int8 (N,) 四大类 /
``fine`` int8 (N,) 12 细类 / ``meta`` json 字符串（来源、run_id、条数、构建时间）。
float16 存储使 1 万张的库约 33 MB，可整库在内存中做一次矩阵乘。
"""

from __future__ import annotations

__all__ = ["KnnError", "EmbeddingBank", "cosine_topk"]

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_K = 15
DEFAULT_TEMPERATURE = 0.07


class KnnError(RuntimeError):
    """嵌入库缺失/非法或查询参数错误。"""


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def cosine_topk(bank: np.ndarray, query: np.ndarray, k: int):
    """返回 (cos, idx)：形状 (Nq,k)，按余弦相似度降序；bank/query 须已归一化。"""
    if k <= 0:
        raise KnnError(f"k 必须为正：{k}")
    k = min(int(k), int(bank.shape[0]))
    sim = query @ bank.T                      # (Nq, Nb)
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(sim, idx, axis=1)
    order = np.argsort(-part, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    cos = np.take_along_axis(part, order, axis=1)
    return cos, idx


class EmbeddingBank:
    """已标注样本的归一化嵌入库 + k 近邻分类。"""

    SCHEMA = "clf4.knn.bank/1"

    def __init__(self, emb: np.ndarray, label: np.ndarray,
                 fine: np.ndarray | None = None, meta: dict | None = None) -> None:
        e = np.asarray(emb, dtype=np.float32)
        if e.ndim != 2:
            raise KnnError(f"emb 必须是二维 (N,D)，实得 {e.shape}")
        if e.shape[0] != len(label):
            raise KnnError(f"emb/label 行数不一致：{e.shape[0]} vs {len(label)}")
        self.emb = _l2norm(e)
        self.label = np.asarray(label, dtype=np.int32)
        self.fine = None if fine is None else np.asarray(fine, dtype=np.int32)
        self.meta = dict(meta or {})

    # ------------------------------------------------------------ 属性
    def __len__(self) -> int:
        return int(self.emb.shape[0])

    @property
    def dim(self) -> int:
        return int(self.emb.shape[1])

    @property
    def class_counts(self) -> dict:
        c = Counter(int(x) for x in self.label)
        return {int(k): int(v) for k, v in sorted(c.items())}

    # ------------------------------------------------------------ 存取
    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": self.SCHEMA, "emb": self.emb.astype(np.float16),
            "label": self.label.astype(np.int8),
            "meta": np.array(json.dumps(self.meta, ensure_ascii=False)),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.fine is not None:
            payload["fine"] = self.fine.astype(np.int8)
        np.savez_compressed(str(p), **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingBank":
        p = Path(path)
        if not p.is_file():
            raise KnnError(f"嵌入库不存在：{p}（先跑 python -m tools.build_knn_bank）")
        with np.load(str(p), allow_pickle=False) as z:
            meta = {}
            if "meta" in z:
                try:
                    meta = json.loads(str(z["meta"]))
                except Exception:                                   # noqa: BLE001
                    meta = {}
            if "schema" in z:
                meta.setdefault("schema", str(z["schema"]))
            return cls(z["emb"].astype(np.float32), z["label"].astype(np.int32),
                       (z["fine"].astype(np.int32) if "fine" in z else None), meta)

    # ------------------------------------------------------------ 查询
    def centroids(self, n_classes: int = 4) -> np.ndarray:
        """各类的归一化类中心（用于 centroid 模式；空类返回值全 0 的行）。"""
        out = np.zeros((n_classes, self.dim), dtype=np.float32)
        for c in range(n_classes):
            m = self.label == c
            if m.any():
                out[c] = _l2norm(self.emb[m].mean(axis=0, keepdims=True))[0]
        return out

    def query(self, emb: np.ndarray, k: int = DEFAULT_K,
              temperature: float = DEFAULT_TEMPERATURE,
              n_classes: int = 4, mode: str = "vote", per_class: int = 3,
              pool_k: int | None = None) -> list[dict]:
        """对 (Nq,D) 嵌入做 kNN；返回每条的 dict（label/cos1/cos2/margin/probs/topk）。

        ``mode``：
        - ``"vote"``（默认）：top-k 邻居按 ``softmax(cos/T)`` 加权投票。行为与既有实现
          逐字一致（历史产物不受影响）。缺点：库内类别极不均衡时，多数类会吃掉投票
          （实测 kitchen 召回仅 0.065）。
        - ``"balanced"``：先在 ``pool_k`` 个近邻里**按类各取前 ``per_class`` 个**求平均
          相似度，再 softmax。对不均衡稳健得多，是本项目在 real 照片上 kitchen/residual
          召回偏低（D-21）的对策。
        - ``"centroid"``：直接与各类归一化类中心求余弦（最省算力，最抗不均衡，但分辨率低）。
        """
        if len(self) == 0:
            raise KnnError("嵌入库为空")
        if mode not in ("vote", "balanced", "centroid"):
            raise KnnError(f"未知 mode：{mode!r}")
        q = _l2norm(np.asarray(emb, dtype=np.float32))
        if q.ndim == 1:
            q = q[None, :]
        if q.shape[1] != self.dim:
            raise KnnError(f"查询维度 {q.shape[1]} 与库 {self.dim} 不一致")
        if mode == "centroid":
            cent = self.centroids(n_classes)
            sims = q @ cent.T                                   # (Nq, C)
            scores = sims.astype(np.float64)
            cos = None
            idx = None
            labs = None
        else:
            kk = k if mode == "vote" else max(int(pool_k or 100), per_class * n_classes)
            cos, idx = cosine_topk(self.emb, q, kk)
            if mode == "vote":
                labs = self.label[idx]
                scores = None
            else:
                scores = np.full((q.shape[0], n_classes), -1.0, dtype=np.float64)
                for row in range(q.shape[0]):
                    c, ii = cos[row], idx[row]
                    cl = self.label[ii]
                    for cls in range(n_classes):
                        v = c[cl == cls]
                        if v.size:
                            m = min(per_class, v.size)
                            scores[row, cls] = float(np.sort(v)[::-1][:m].mean())
                labs = None
        out: list[dict] = []
        for row in range(q.shape[0]):
            if mode == "vote":
                c, ii = cos[row], idx[row]
                row_labs = labs[row]
                w = np.exp((c - c.max()) / max(temperature, 1e-6))
                probs = np.zeros(n_classes, dtype=np.float64)
                for cls in range(n_classes):
                    m = row_labs == cls
                    if m.any():
                        probs[cls] = float(w[m].sum())
            else:
                sc = scores[row].copy()
                if mode == "balanced":
                    sc = np.where(sc < -0.999, sc.min(), sc)
                # 参照点=本图最高分。**不要**试图把参照点换成绝对相似度常数：
                # softmax 对"所有 logit 同加一个常数"不变，因此那种写法数学上是空操作
                # （2026-10-06 实测：NLL 曲面沿 (ref, T) 出现平坦脊，拟合值在两个边界
                # 之间乱跳而概率完全相同）。要让"绝对相似度"进入置信度，只能把它做成
                # 第 5 个 null 类或独立的开放集门限，见 docs/37 §7。
                m = sc.max()
                w = np.exp((sc - m) / max(temperature, 1e-6))
                probs = w.astype(np.float64)
                ii = idx[row] if idx is not None else None
            total = probs.sum()
            probs = probs / total if total > 0 else np.full(n_classes, 1.0 / n_classes)
            if mode == "vote":
                c, ii = cos[row], idx[row]
            if mode == "vote":
                cos1 = float(c[0])
                cos2 = float(c[1]) if len(c) > 1 else None
            elif mode == "balanced":
                top = np.sort(cos[row])[::-1]
                cos1 = float(top[0])
                cos2 = float(top[1]) if top.size > 1 else None
            else:
                srt = np.sort(scores[row])[::-1]
                cos1 = float(srt[0])
                cos2 = float(srt[1]) if srt.size > 1 else None
            fine_top = None
            if self.fine is not None and ii is not None:
                fc = Counter(int(x) for x in self.fine[ii])
                fine_top = int(max(fc, key=lambda kk: (fc[kk], -kk)))
            out.append({
                "label": int(np.argmax(probs)), "cos1": cos1, "cos2": cos2,
                "margin": (None if cos2 is None else float(cos1 - cos2)),
                "probs": [float(x) for x in probs],
                "topk_labels": ([int(x) for x in labs[0]] if mode == "vote" else []),
                "topk_cos": ([float(x) for x in cos[row]] if cos is not None else []),
                "scores": ([float(x) for x in scores[row]]
                           if scores is not None else []),
                "fine_top": fine_top,
                "neighbor_id": (int(ii[0]) if ii is not None and len(ii) else None),
                "mode": mode,
            })
        return out


def build_bank_from_arrays(emb: np.ndarray, label: np.ndarray,
                           fine: np.ndarray | None = None, **meta) -> EmbeddingBank:
    """便捷构造（供工具与测试复用）。"""
    return EmbeddingBank(emb, label, fine, meta)
