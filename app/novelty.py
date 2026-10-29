"""app.novelty - 嵌入 kNN 新颖度门（T-L10 A）。

为什么单独设门
--------------
四分类头是闭集 softmax：训练池里没有的物体（不锈钢盆、库外杂物、屏幕照片）
也会被自信地答成某个已知大类（用户实拍反馈的根因，docs/37 D-28）。
置信度门抓不到"高置信度错误"，而**嵌入空间 top-1 余弦**衡量的是
"这张图在训练库里有没有近亲"，是与置信度独立的拒识证据：

    cos1 < tau_cos  ->  novel=True（判为库外/新颖，转人工，不猜）

契约（T-L10 A）
---------------
- NoveltyGate(cfg)，cfg 键：bank_path / tau_cos / margin / topk；
- available：**懒加载**，绝不抛异常（库缺失/损坏/版本不符都只是 False）；
- score(emb)：emb 为 (C,) 或 (1, C)，返回
  {cos1, cos2, margin, novel, tau_cos, neighbors:[{label, cos, sha1}] top3}
  （库不可用时返回同结构降级值：cos1=None、novel=False，绝不因为"量不出来"
  就拒识全部图片）。

嵌入库（tools/novelty_bank.py 产物 bank.npz）
---------------------------------------------
- vectors  float16 (N, 128)：PCA 投影 + L2 归一化后的训练池嵌入；
- labels   int8 (N)：大类 id（0..3，clf4.mapping.CATEGORY_KEYS 同序）；
- sha1     (N,)：来源图内容 sha1；
- pca_mean float32 (D,)，pca_comp float32 (128, D)：
  投影口径 z = (emb - pca_mean) @ pca_comp.T，再 L2 归一化。
  T1（mobilenet_v3_large-kd-fp16）embedding 维 D = 1280。
- 兼容**无 PCA** 的小库（只有 vectors/labels）：此时向量必须已是模型空间、已归一化。
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

__all__ = ["NoveltyGate", "DEFAULT_BANK", "CATEGORY_KEYS"]

DEFAULT_BANK = "artifacts/clf4/novelty/bank.npz"
CATEGORY_KEYS = ("recyclable", "hazardous", "kitchen", "residual")
DEFAULT_TAU_COS = 0.60
DEFAULT_MARGIN = 0.02
DEFAULT_TOPK = 3


def _as_float(value, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(out):
        return float(default)
    return out


class NoveltyGate:
    """嵌入 kNN 新颖度门。线程安全；库懒加载，缺失时整体降级（绝不阻断主链路）。"""

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = dict(cfg or {})
        self.bank_path = str(cfg.get("bank_path") or DEFAULT_BANK)
        self.tau_cos = _as_float(cfg.get("tau_cos"), DEFAULT_TAU_COS)
        self.margin = _as_float(cfg.get("margin"), DEFAULT_MARGIN)
        self.topk = max(1, int(cfg.get("topk") or DEFAULT_TOPK))
        self._vectors = None          # (N, P) float32，已 L2 归一化
        self._labels = None           # (N,) int
        self._sha1 = None             # (N,) str
        self._mean = None             # (D,) float32 或 None（无 PCA 模式）
        self._comp = None             # (P, D) float32 或 None
        self._dim_in = None           # 模型 embedding 维 D
        self._err = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ 状态
    @property
    def available(self) -> bool:
        """库是否可用。懒加载；任何异常都吞掉并返回 False。"""
        if self._vectors is not None:
            return True
        if self._err is not None:
            return False
        with self._lock:
            if self._vectors is not None:
                return True
            try:
                self._load()
            except Exception as exc:                              # noqa: BLE001
                self._err = type(exc).__name__ + ": " + str(exc)
        return self._vectors is not None

    @property
    def dim(self) -> int | None:
        """模型 embedding 维（库不可用时 None）。"""
        self.available
        return self._dim_in

    @property
    def n_bank(self) -> int:
        """库内向量条数（库不可用时 0）。"""
        return 0 if self._vectors is None else int(self._vectors.shape[0])

    @property
    def error(self) -> str | None:
        return self._err

    def _load(self) -> None:
        path = Path(self.bank_path)
        if not path.is_file():
            raise FileNotFoundError("novelty bank 不存在：" + self.bank_path)
        try:
            data = np.load(str(path), allow_pickle=False)
        except Exception:                                        # noqa: BLE001
            data = np.load(str(path), allow_pickle=True)         # 手工建的 object 数组合集
        keys = set(getattr(data, "files", []))
        if "vectors" not in keys or "labels" not in keys:
            raise ValueError("bank.npz 缺 vectors/labels 键：" + ",".join(sorted(keys)))
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        labels = np.asarray(data["labels"]).astype(np.int64).reshape(-1)
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError(f"bank vectors 形状非法：{vectors.shape}")
        if labels.shape[0] != vectors.shape[0]:
            raise ValueError(f"bank labels 长度 {labels.shape[0]} 与 vectors "
                             f"{vectors.shape[0]} 不一致")
        if not np.all(np.isfinite(vectors)):
            raise ValueError("bank vectors 含 NaN/Inf")
        # 防御性再归一化（float16 存储会带来极小范数漂移）
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.clip(norm, 1e-12, None)

        mean = comp = None
        if "pca_comp" in keys:
            comp = np.asarray(data["pca_comp"], dtype=np.float32)
            if comp.ndim != 2 or comp.shape[0] != vectors.shape[1]:
                raise ValueError(f"pca_comp 形状非法：{comp.shape}（需 (P, D)）")
            if "pca_mean" not in keys:
                raise ValueError("bank 有 pca_comp 但缺 pca_mean")
            mean = np.asarray(data["pca_mean"], dtype=np.float32).reshape(-1)
            if mean.shape[0] != comp.shape[1]:
                raise ValueError(f"pca_mean 长度 {mean.shape[0]} 与 pca_comp 列数 "
                                 f"{comp.shape[1]} 不一致")
            dim_in = int(comp.shape[1])
        else:
            dim_in = int(vectors.shape[1])

        sha1 = None
        if "sha1" in keys:
            sha1 = np.asarray(data["sha1"]).astype(str).reshape(-1)
            if sha1.shape[0] != vectors.shape[0]:
                sha1 = None
        if sha1 is None:
            sha1 = np.asarray([""] * vectors.shape[0])

        self._vectors = vectors
        self._labels = labels
        self._sha1 = sha1
        self._mean = mean
        self._comp = comp
        self._dim_in = dim_in

    def describe(self) -> dict:
        """给模型卡/报告用的只读描述。"""
        return {"bank_path": self.bank_path, "available": bool(self.available),
                "tau_cos": self.tau_cos, "margin": self.margin, "topk": self.topk,
                "n_bank": self.n_bank, "dim": self.dim, "error": self._err}

    # ------------------------------------------------------------ 打分
    def project(self, emb) -> np.ndarray:
        """(emb - pca_mean) @ pca_comp.T 后 L2 归一化；返回 (1, P) float32。

        库不可用时抛 RuntimeError（数学上无法投影）；score() 会先检查并降级，不会走到这里。
        """
        if not self.available:
            raise RuntimeError("novelty bank 不可用：" + str(self._err))
        arr = np.asarray(emb, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError(f"emb 形状非法：{np.shape(emb)}（需 (C,) 或 (1, C)）")
        if self._dim_in is not None and arr.shape[1] != self._dim_in:
            raise ValueError(f"emb 维度 {arr.shape[1]} 与库期望 {self._dim_in} 不一致")
        if not np.all(np.isfinite(arr)):
            raise ValueError("emb 含 NaN/Inf")
        if self._comp is not None and self._mean is not None:
            z = (arr - self._mean) @ self._comp.T
        else:
            z = arr
        norm = np.linalg.norm(z, axis=1, keepdims=True)
        return (z / np.clip(norm, 1e-12, None)).astype(np.float32)

    def _degraded(self, reason: str) -> dict:
        return {"cos1": None, "cos2": None, "margin": None, "novel": False,
                "tau_cos": self.tau_cos, "margin_ok": None, "neighbors": [],
                "available": False, "reason": reason, "error": self._err}

    def score(self, emb) -> dict:
        """对一个 embedding 打分。库不可用 -> 同结构降级值（novel=False）；输入非法 -> ValueError。"""
        if not self.available:
            return self._degraded("novelty_bank_unavailable")
        z = self.project(emb)
        sims = (self._vectors @ z[0]).astype(np.float32)
        k = min(self.topk, sims.shape[0])
        if k == sims.shape[0]:
            idx = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, k - 1)[:k]
            idx = part[np.argsort(-sims[part])]
        neighbors = [{"label": int(self._labels[i]), "cos": float(sims[i]),
                      "sha1": str(self._sha1[i])} for i in idx]
        cos1 = neighbors[0]["cos"]
        cos2 = neighbors[1]["cos"] if len(neighbors) > 1 else None
        margin = None if cos2 is None else float(cos1 - cos2)
        novel = bool(cos1 < self.tau_cos)
        return {
            "cos1": cos1, "cos2": cos2, "margin": margin, "novel": novel,
            "tau_cos": self.tau_cos,
            "margin_ok": (None if margin is None else bool(margin >= self.margin)),
            "neighbors": neighbors, "available": True,
            "reason": "novelty_below_threshold" if novel else "ok", "error": None,
        }

    def __repr__(self) -> str:                                   # pragma: no cover
        return (f"NoveltyGate(bank_path={self.bank_path!r}, tau_cos={self.tau_cos}, "
                f"n_bank={self.n_bank}, available={bool(self.available)})")
