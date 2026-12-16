@echo off
chcp 65001 >nul
cd /d "%~dp0"
title OCS AI Bridge (Local)
echo 正在启动 OCS AI Bridge 本地服务...
python server.py
echo.
echo 服务已停止。
pause
