"""图表生成包（F1–F7；契约 §14.2 / docs\\07 §14）。

模块
----
- `style`：全局出图风格、方法配色、双格式保存、provenance 与 manifest 登记
- `builders`：各图族的构造器（数据 → matplotlib Figure）
- `specs`：把 report spec 变成图（供 `analysis.report` 与 `tools/make_figures` 共用）

约定
----
- 所有图必须：① 由脚本生成；② 写旁挂 `.provenance.json`；③ 登记到
  `artifacts/figures/manifest.csv`；④ 图内标注 $n$ 与 CI。
- 本包**只读** `artifacts/runs`、`artifacts/metrics`、`data/splits`；
  **只新建** `artifacts/figures`、`artifacts/tables`、`artifacts/reports`。
"""
