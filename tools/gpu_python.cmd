@echo off
REM GPU training environment entry point (Windows).
REM ---------------------------------------------------------------------------
REM Why not a conda env:
REM   - conda create crashes on this machine once envs_dirs is configured
REM     (verified 2026-10-04; --no-plugins does not help)
REM   - C: had only ~2 GB free; the CUDA env needs ~4.5 GB, so it lives on the
REM     workspace disk instead:  D:\wood\_venv\gpu
REM
REM   interpreter : D:\wood\_venv\gpu\Scripts\python.exe
REM   contents    : python 3.13.16 + torch 2.14.1+cu126 + torchvision 0.29.1+cu126
REM                 + the rest of requirements-gpu.txt
REM   hardware    : NVIDIA GeForce RTX 4060 Laptop GPU (8 GB, driver 560.94)
REM
REM Usage (from the repo root D:\wood):
REM   tools\gpu_python.cmd -c "import torch; print(torch.cuda.is_available())"
REM   tools\gpu_python.cmd -m pytest tests -q
REM   tools\gpu_python.cmd -m train.finetune --config configs/train_msp.yaml --seed 0
REM
REM NOTE: the GPU env is for TRAINING and EXPORT only. Analysis and the test
REM suite keep using the `wood` conda env (CPU), which is the verified baseline.
REM
REM NOTE: this file must stay pure ASCII. cmd.exe parses it as cp936 on a
REM Chinese Windows, so UTF-8 CJK comments in a .cmd produce spurious
REM "'xxx' is not recognized as an internal or external command" lines on
REM stderr (exit code stays 0, but the noise is confusing).  Verified 2026-10-04.
REM ---------------------------------------------------------------------------
setlocal
set PYTHONIOENCODING=utf-8
"D:\wood\_venv\gpu\Scripts\python.exe" %*
exit /b %ERRORLEVEL%
