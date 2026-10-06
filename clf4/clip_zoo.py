# -*- coding: utf-8 -*-
"""clf4.clip_zoo - CLIP 零样本证据通道（D-39）。

问题
----
`gcnet_eb3v3` 是闭集四分类器：训练池里没出现过的物体（不锈钢盆、陶瓷碗、
旧台灯罩）只能被硬塞进某个已知类，且往往置信度很高（过度自信）。
用户实拍反馈的根因就是这个"闭集假设"。

做法
----
引入 OpenAI CLIP ViT-B/32 做**开放词表**零样本判定：
- 词表见 `clf4.prompts4`（98 个物体 × 4 模板 = 392 条英文提示）；
- 每个物体取模板平均、再归一化，得物体向量；每个大类取所属物体平均、归一化，
  得类向量；
- 图像向量与类向量的余弦 × CLIP 温度 → softmax，得四类概率（第 5 条证据）；
- 图像向量与物体向量的最大余弦 = **词表贴近度**，是比 kNN 更鲁棒的新颖度信号
  （kNN 只能回答"训练池里有没有近亲"，CLIP 能回答"这个词表里有没有对得上的物体"）。

它不改论文主线：`/predict` 一字不动，本模块只服务于 `/classify` 的四分类分支，
且由 `classifier4.clip_enabled` 显式开关（关闭时行为与 D-37 完全一致）。

权重
----
`artifacts/clip/ViT-B-32.pt`（338 MB，来自 OpenAI 官方 CDN，不入库）。
"""

from __future__ import annotations

import threading
import warnings
from pathlib import Path

import numpy as np

__all__ = ["ClipZeroShot", "ClipError", "CLIP_IMAGE_DIM", "clip_transform"]

# OpenAI 官方 CLIP 图像预处理常量（ViT-B/32 / ResNet 通用）
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def clip_transform(model):
    """复刻 openai/CLIP 的 Compose（Resize→CenterCrop→RGB→ToTensor→Normalize）。

    为什么要自己写：`clip.load()` 会联网下载，这里需从**本地 jit 归档**装载，
    官方预处理因此要手工重建；顺序与常量必须逐位一致，否则零样本概率会系统性偏移。
    """
    from PIL import Image
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
    bicubic = getattr(Image, "Resampling", Image).BICUBIC
    # 普通 CLIP 对象把分辨率挂在子模块上（model.visual.input_resolution），
    # jit 归档才挂在顶层；两者都要兼容（D-39 实测）。
    res = getattr(model, "input_resolution", None)
    if res is None:
        res = getattr(getattr(model, "visual", None), "input_resolution", None)
    n_px = int(res) if res is not None else 224      # 可能是 int 或 0 维 tensor
    return Compose([
        Resize(n_px, interpolation=bicubic),
        CenterCrop(n_px),
        lambda image: image.convert("RGB"),
        ToTensor(),
        Normalize(CLIP_MEAN, CLIP_STD),
    ])


def _clip_transform(model):
    return clip_transform(model)


def _load_local_clip(path, device="cpu"):
    """从**本地** OpenAI CLIP 权重装载普通（非 jit）模型。

    为什么不能用 `clip.load()`：见 D-39。为什么不能直接用 `torch.jit.load()`：
    OpenAI 发布的 ViT-B-32.pt 是在 **cuda:0 上 trace** 的，图里硬编码了
    `torch.to(..., device("cuda:0"))`，在纯 CPU 机器上会抛
    "Could not run 'aten::empty_strided' with arguments from the 'CUDA' backend"。
    官方 `clip.load(jit=False)` 的解法就是**取出 state_dict 重建普通模型**，此处照做。
    """
    import torch
    from clip.clip import build_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jit_model = torch.jit.load(str(path), map_location="cpu").eval()
        model = build_model(jit_model.state_dict())
    model = model.to(device)
    if str(device) == "cpu":
        model = model.float()
    model.eval()
    return model, clip_transform(model)

CLIP_IMAGE_DIM = 512               # ViT-B/32 的图像/文本共享维度

# 多视图集合（D-40）。中心裁剪是官方口径；full/wide 用于主体占满画面的手机近拍照，
# 官方 Resize+CenterCrop 会把物体边缘裁掉，导致零样本判定偏移。
VIEW_SET_CENTER = ("center",)
VIEW_SET_FLIP = ("center", "center_flip")
VIEW_SET_FULL = ("center", "full", "full_flip")
VIEW_SET_ALL = ("center", "center_flip", "full", "full_flip", "wide", "wide_flip")
DEFAULT_WEIGHTS = "artifacts/clip/ViT-B-32.pt"
DEFAULT_MODEL_NAME = "ViT-B/32"


class ClipError(RuntimeError):
    """CLIP 装载失败（缺权重 / 缺依赖）。上层必须降级为"无 CLIP 通道"。"""


class ClipZeroShot:
    """CLIP 零样本判定器（进程内单例式使用；线程安全懒加载）。"""

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS,
                 model_name: str = DEFAULT_MODEL_NAME, device: str = "cpu",
                 logit_scale: float | None = None) -> None:
        self.weights_path = str(weights_path)
        self.model_name = str(model_name)
        self.device = str(device)
        self._lock = threading.Lock()
        self._model = None
        self._preprocess = None
        self._cls_emb = None
        self._obj_emb = None
        self._obj_meta = None
        self._scale = None
        self._n_px = 224
        self._logit_scale_override = logit_scale
        self.load_error: str | None = None

    # ------------------------------------------------------------------ 装载
    @property
    def loaded(self) -> bool:
        return self._model is not None and self._cls_emb is not None

    def _repo_root(self) -> Path:
        """仓库根（clf4/ 的上一级）；相对权重路径按此解析。"""
        return Path(__file__).resolve().parents[1]

    def _resolve_weights(self) -> Path:
        p = Path(self.weights_path)
        return p if p.is_absolute() else (self._repo_root() / p)

    def _ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            path = self._resolve_weights()
            if not path.is_file():
                raise ClipError("CLIP 权重缺失：%s" % path)
            try:
                import torch
                import clip                                    # noqa: N813
            except Exception as exc:                            # noqa: BLE001
                raise ClipError("CLIP 依赖不可用：%s: %s" % (type(exc).__name__, exc))
            # 注意：clip-by-openai 1.1 的 clip.load() 只接受模型名并**强制从 OpenAI CDN
            # 下载到 ~/.cache/clip（C 盘）**，既不支持本地权重也不允许改目录（D-39 实测）。
            # 官方 ViT-B-32.pt 本身就是 torch.jit 归档，直接 jit 载入即可，零 C 盘写入。
            try:
                model, preprocess = _load_local_clip(path, self.device)
            except Exception as exc:                            # noqa: BLE001
                raise ClipError("CLIP 装载失败：%s: %s" % (type(exc).__name__, exc))
            self._model, self._preprocess = model, preprocess
            _r = getattr(model, "input_resolution", None)
            if _r is None:
                _r = getattr(getattr(model, "visual", None), "input_resolution", None)
            self._n_px = int(_r) if _r is not None else 224

            from clf4.prompts4 import obj_meta
            meta = obj_meta()
            flat, owners = [], []
            for i, m in enumerate(meta):
                for p in m["prompts"]:
                    flat.append(p)
                    owners.append(i)
            with torch.no_grad():
                # 本镜像版 clip.tokenize 无 truncate 形参（D-39 实测）；
                # 词表均为短句，tokenizer 自带 77 token 上下文截断。
                tok = clip.tokenize(flat)
                tf = model.encode_text(tok.to(self.device))
                tf = tf / tf.norm(dim=-1, keepdim=True)
                tf = tf.double()
                # 物体向量 = 该物体所有模板的平均（再归一化）
                n_obj = len(meta)
                obj_emb = np.zeros((n_obj, tf.shape[1]), dtype=np.float64)
                np.add.at(obj_emb, np.asarray(owners), tf.cpu().numpy())
                counts = np.bincount(np.asarray(owners), minlength=n_obj).astype(np.float64)
                obj_emb /= np.maximum(counts, 1.0)[:, None]
                obj_emb /= np.maximum(np.linalg.norm(obj_emb, axis=1, keepdims=True), 1e-12)
                # 类向量 = 该类所属物体的平均（再归一化）
                cids = np.asarray([m["cid"] for m in meta])
                n_cls = int(cids.max()) + 1
                cls_emb = np.zeros((n_cls, obj_emb.shape[1]), dtype=np.float64)
                np.add.at(cls_emb, cids, obj_emb)
                ccounts = np.bincount(cids, minlength=n_cls).astype(np.float64)
                cls_emb /= np.maximum(ccounts, 1.0)[:, None]
                cls_emb /= np.maximum(np.linalg.norm(cls_emb, axis=1, keepdims=True), 1e-12)
                self._scale = float(self._logit_scale_override
                                    if self._logit_scale_override
                                    else float(model.logit_scale.exp().item()))
            self._obj_emb, self._cls_emb, self._obj_meta = obj_emb, cls_emb, meta
            self.load_error = None

    # ------------------------------------------------------------------ 推理
    def encode_image(self, image, preprocessed: bool = False) -> np.ndarray:
        """返回 L2 归一化后的图像向量（可复用于 kNN / 新颖度）。"""
        self._ensure_loaded()
        import torch
        with torch.no_grad():
            if preprocessed:
                x = image
            else:
                x = self._preprocess(image.convert("RGB")).unsqueeze(0)
            f = self._model.encode_image(x.to(self.device))
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()[0].astype(np.float32)

    def predict(self, image, preprocessed: bool = False, topk: int = 5) -> dict:
        """零样本判定。

        返回：
            probs        : np.ndarray[4]，GB/T 四大类概率（与 coarse 同口径，可直接融合）
            label        : 四类 argmax
            conf         : 四类最大概率
            obj_top      : top-k 物体 [{key, zh, coarse, cid, cos}]（界面"具体是什么东西"）
            obj_cos      : top-1 物体余弦（词表贴近度，越大越像词表里的东西）
            prompt_all_cos: 与**全部**物体向量的最大余弦（= obj_cos，保留同义字段）
            image_emb    : np.ndarray[512]，L2 归一化图像向量
        """
        emb = self.encode_image(image, preprocessed=preprocessed)
        return self._post(emb, topk)

    def _post(self, emb, topk: int = 5) -> dict:
        """由 L2 归一化图像向量生成零样本判定（predict 与 predict_views 共用）。"""
        sim = self._obj_emb @ emb.astype(np.float64)
        order = np.argsort(sim)[::-1]
        if topk and topk > 0:
            order = order[:int(topk)]
        obj_top = []
        for i in order:
            m = self._obj_meta[int(i)]
            obj_top.append({"key": m["key"], "zh": m["zh"], "en": m["en"],
                            "coarse": m["coarse"], "cid": int(m["cid"]),
                            "cos": round(float(sim[int(i)]), 6)})
        logits = self._scale * (self._cls_emb @ emb.astype(np.float64))
        z = logits - logits.max()
        p = np.exp(z)
        p = p / p.sum()
        label = int(np.argmax(p))
        # 原始类 logits 一并回传：TTA / 多模型融合必须在 **logit 空间**做平均，
        # 在概率空间平均会破坏 softmax 的几何（D-39 评测工具依赖此字段）。
        return {"probs": p, "class_logits": logits, "label": label, "conf": float(p[label]),
                "obj_top": obj_top,
                "obj_cos": round(float(sim[order[0]]), 6) if len(order) else None,
                "prompt_all_cos": round(float(sim.max()), 6),
                "obj_best_key": (self._obj_meta[int(order[0])]["key"] if len(order) else None),
                "obj_best_zh": (self._obj_meta[int(order[0])]["zh"] if len(order) else None),
                "image_emb": emb, "scale": self._scale}

    # ------------------------------------------------- 多视图零样本（D-40）
    def _view_tensor(self, image, view: str):
        """构造单个视图的张量；视图定义见 VIEW_SET_*。"""
        from PIL import Image
        from torchvision.transforms import (Compose, Resize, CenterCrop,
                                            ToTensor, Normalize)
        bicubic = getattr(Image, "Resampling", Image).BICUBIC
        n = int(self._n_px)
        img = image.convert("RGB")
        flip = view.endswith("_flip")
        base = view[:-5] if flip else view
        if base == "center":
            v = Compose([Resize(n, interpolation=bicubic), CenterCrop(n)])(img)
        elif base == "full":
            v = Resize((n, n), interpolation=bicubic)(img)
        elif base == "wide":
            w, h = img.size
            s = n / float(min(w, h))
            v = img.resize((max(n, int(round(w * s))), max(n, int(round(h * s)))), bicubic)
            if v.size[0] < n or v.size[1] < n:
                v = Resize((n, n), interpolation=bicubic)(v)
            v = CenterCrop(n)(v)
        else:
            raise ValueError("未知视图：%s" % view)
        if flip:
            v = v.transpose(Image.FLIP_LEFT_RIGHT)
        return Compose([ToTensor(), Normalize(CLIP_MEAN, CLIP_STD)])(v)

    def predict_views(self, image, views=None, topk: int = 5) -> dict:
        """多视图零样本判定：在归一化图像向量空间取平均（再归一化）。

        返回字段与 predict() 一致，另加 views / n_views。
        单视图时退化为 predict()，数值逐位一致。
        """
        self._ensure_loaded()
        views = list(views or VIEW_SET_CENTER)
        if len(views) == 1:
            out = self.predict(image, topk=topk)
            out["views"] = views
            out["n_views"] = 1
            return out
        import torch
        batch = torch.stack([self._view_tensor(image, v) for v in views], dim=0)
        with torch.no_grad():
            f = self._model.encode_image(batch.to(self.device))
            f = f / f.norm(dim=-1, keepdim=True)
            f = f.mean(dim=0)
            f = f / f.norm(dim=-1, keepdim=True)
        emb = f.cpu().numpy().astype(np.float64)
        out = self._post(emb, topk)
        out["views"] = views
        out["n_views"] = len(views)
        return out
