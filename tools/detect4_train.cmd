@echo off
cd /d D:\wood
set PYTHONIOENCODING=utf-8
"D:\wood\_venv\gpu\Scripts\python.exe" -u -m tools.train_detect4 --epochs 12 --batch 4 --patience 3 --report --device cuda > "D:\wood\artifacts\clf4r\logs\detect4.log" 2>&1
echo exit=%ERRORLEVEL%>> "D:\wood\artifacts\clf4r\logs\detect4.log"