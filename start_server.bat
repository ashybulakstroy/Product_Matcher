@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.14 -V >nul 2>&1
    if errorlevel 1 (
        python -c "import sys; sys.exit(sys.version_info[:2] != (3, 14))" || (
            echo Python 3.14 required.
            exit /b 1
        )
        python -m venv .venv || exit /b 1
    ) else (
        py -3.14 -m venv .venv || exit /b 1
    )
    echo Pending>".venv\install.pending"
)
if exist ".venv\install.pending" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
    del ".venv\install.pending"
)
".venv\Scripts\python.exe" -m App
