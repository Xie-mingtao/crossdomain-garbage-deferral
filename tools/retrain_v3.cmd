@echo off
set PYTHONIOENCODING=utf-8
if not exist D:\wood\artifacts\clf4r\logs mkdir D:\wood\artifacts\clf4r\logs
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\wood\tools\retrain_v3.ps1 >> D:\wood\artifacts\clf4r\logs\retrain_v3_stdout.log 2>&1
exit /b %ERRORLEVEL%