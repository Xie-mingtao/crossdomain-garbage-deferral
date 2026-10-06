@echo off
cd /d D:\wood
set PYTHONIOENCODING=utf-8
if not exist "D:\wood\artifacts\clf4r_lodo\logs" mkdir "D:\wood\artifacts\clf4r_lodo\logs"
"D:\wood\_venv\gpu\Scripts\python.exe" -m clf4.train --model gcnet_eb3 --samples data4/splits/samples4v3_lodo_hh.csv --raw . --out artifacts/clf4r_lodo --tag lodo_hh --epochs1 3 --epochs2 18 --batch 24 --aug-profile strong --device cuda --num-workers 4 > "D:\wood\artifacts\clf4r_lodo\logs\train_lodo_hh.log" 2>&1
echo EXIT=%ERRORLEVEL%>> "D:\wood\artifacts\clf4r_lodo\logs\train_lodo_hh.log"