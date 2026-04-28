@echo off
chcp 65001 >nul
echo.
echo ===========================================================
echo   SiniestralIA Bogota -- Sistema Multi-Agente de IA
echo ===========================================================
echo.

cd /d "%~dp0"

if not exist "venv\" (
    echo [1/4] Creando entorno virtual...
    python -m venv venv
) else (
    echo [1/4] Entorno virtual OK
)

echo [2/4] Activando entorno virtual...
call venv\Scripts\activate.bat

echo [3/4] Instalando dependencias...
pip install -r requirements.txt --quiet

echo [4/4] Verificando Ollama...
ollama list >nul 2>&1
if errorlevel 1 (
    echo ADVERTENCIA: Ollama no detectado. Asegurate de tenerlo corriendo.
) else (
    echo Ollama detectado correctamente.
)

echo.
echo ===================================================
echo  Iniciando en http://localhost:8501
echo  Presiona Ctrl+C para detener
echo ===================================================
echo.

set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

streamlit run app\streamlit_app.py --server.port 8501 --server.headless false

pause
