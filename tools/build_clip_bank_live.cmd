@echo off
REM Build the CLIP kNN bank used by the live service (includes household30, the
REM synthetic set the deployed coarse head was trained on, so the bank mirrors the
REM deployed training pool). Runs on the GPU venv. Log: artifacts/clip/bank_live.log
set PYTHONIOENCODING=utf-8
cd /d D:\wood
D:\wood\_venv\gpu\Scripts\python.exe -u -m tools.clip_bank ^
  --bank-from garbage12:train,household30:train,realwaste:train,trashbox:train,trashnet:train ^
  --limit-per-split 4000 ^
  --eval-on household30:test ^
  --fit-bias-from garbage12:val ^
  --views flip ^
  --save-bank ^
  --bank-out artifacts\clip\bank_clip_live.npz ^
  --dump artifacts\clip\bank_live_eval.json > artifacts\clip\bank_live.log 2>&1
echo EXIT=%ERRORLEVEL% >> artifacts\clip\bank_live.log
