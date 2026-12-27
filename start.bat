@echo off
chcp 65001 >nul
echo === Запуск MK Family AI-гид ===
echo Веб-чат:          http://localhost:8000
echo Панель оператора: http://localhost:8000/dashboard
echo Healthcheck:      http://localhost:8000/health
py -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
pause
