@echo off
title SiniestrealIA - Servidor Publico

echo Cerrando tuneles ngrok anteriores...
taskkill /F /IM ngrok.exe >nul 2>&1

echo Iniciando SiniestrealIA Bogota...
start /b .\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501

echo Servidor Streamlit iniciado en puerto 8501.
echo.
echo Esperando 5 segundos antes de abrir ngrok...
timeout /t 5 /nobreak >nul

echo Iniciando Tunnel Ngrok...
echo Link publico:
ngrok http 8501 --url=chiastic-unsinuously-gayle.ngrok-free.dev

pause