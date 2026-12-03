@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 啟動合體版 A (Hybrid A) 機器人與即時戰情監控台...
start "HybridA_Bot" cmd /k py -3.10 hybrid_a_bot.py
timeout /t 2 /nobreak >nul
start "HybridA_Dashboard" cmd /k py -3.10 hybrid_a_dashboard.py
echo 已啟動！瀏覽器將自動開啟 http://127.0.0.1:8765
pause
