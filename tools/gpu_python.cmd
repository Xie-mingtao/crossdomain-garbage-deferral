@echo off
REM GPU 训练环境入口（Windows）
REM ---------------------------------------------------------------------------
REM 为什么不是 conda env：本机 conda 在配置 envs_dirs 后 `conda create` 会崩
REM （2026-10-04 实测，--no-plugins 也无效），且 C 盘只剩 ~2 GB 放不下 4.5 GB 的
REM CUDA 环境。故改用 venv 建在**工作区所在盘**：
REM
REM   解释器: D:\wood\_venv\gpu\Scripts\python.exe
REM   内容  : python 3.13.16 + torch 2.14.1+cu126 + torchvision 0.29.1+cu126
REM           + requirements-gpu.txt 的其余依赖
REM   硬件  : NVIDIA GeForce RTX 4060 Laptop GPU（8 GB，driver 560.94）
REM
REM 用法（在仓库根 D:\wood 下）：
REM   tools\gpu_python.cmd -c "import torch; print(torch.cuda.is_available())"
REM   tools\gpu_python.cmd -m pytest tests -q
REM   tools\gpu_python.cmd -m train.finetune --config configs/train_msp.yaml --seed 0
REM
REM 注意：GPU 环境只用于**训练与导出**；分析与测试仍以 `wood`（CPU）为已验证基线。
REM ---------------------------------------------------------------------------
setlocal
set PYTHONIOENCODING=utf-8
"D:\wood\_venv\gpu\Scripts\python.exe" %*
exit /b %ERRORLEVEL%
