@echo off
chcp 65001 >nul
title VuralAI Mod — Qwen3-Coder-480B V5.5 Ultra (Tek Tikla Calistir / One-Click Run)
setlocal enabledelayedexpansion

echo ============================================================================
echo   VuralAI Mod — Qwen3-Coder-480B-A35B V5.5 Ultra (67.69 GB · 160/160 Uzman)
echo   Noncommercial Use Only · Commercial Licensing: https://www.vuralai.com
echo ============================================================================
echo.

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

REM 1. Choose Python executable (space-safe: always call "%PY_EXE%" %PY_ARGS%)
set "PY_EXE="
set "PY_ARGS="
if exist "%ROOT%\.venv\Scripts\python.exe" (
    set "PY_EXE=%ROOT%\.venv\Scripts\python.exe"
    goto :check_deps
)

where python >nul 2>&1
if %errorlevel%==0 (
    python -c "import torch, numpy, huggingface_hub; assert torch.cuda.is_available()" >nul 2>&1
    if !errorlevel!==0 (
        set "PY_EXE=python"
        echo [OK] Mevcut CUDA PyTorch ortami algilandi.
        goto :find_model
    )
)

where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -c "import torch, numpy, huggingface_hub; assert torch.cuda.is_available()" >nul 2>&1
    if !errorlevel!==0 (
        set "PY_EXE=py"
        set "PY_ARGS=-3"
        echo [OK] Mevcut CUDA PyTorch ortami (py -3) algilandi.
        goto :find_model
    )
)

REM Create isolated .venv and install CUDA PyTorch + requirements automatically
echo [1/3] CUDA PyTorch ortami hazirlaniyor (.venv)...
set "BASE_EXE="
set "BASE_ARGS="
where python >nul 2>&1
if %errorlevel%==0 (
    set "BASE_EXE=python"
) else (
    where py >nul 2>&1
    if !errorlevel!==0 (
        set "BASE_EXE=py"
        set "BASE_ARGS=-3"
    )
)
if not defined BASE_EXE (
    echo [HATA] Python 3.10+ bulunamadi!
    echo Lutfen https://www.python.org/downloads/ adresinden Python kurun ("Add Python to PATH" secili).
    pause
    exit /b 1
)

"%BASE_EXE%" %BASE_ARGS% -m venv "%ROOT%\.venv"
if errorlevel 1 (
    echo [HATA] .venv olusturulamadi!
    pause
    exit /b 1
)
set "PY_EXE=%ROOT%\.venv\Scripts\python.exe"
set "PY_ARGS="

:check_deps
"%PY_EXE%" %PY_ARGS% -c "import torch, numpy, huggingface_hub; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    echo [1/3] PyTorch CUDA 12.4 ve bagimliliklar kuruluyor (ilk seferde ~2.5 GB)...
    "%PY_EXE%" %PY_ARGS% -m pip install --upgrade pip
    "%PY_EXE%" %PY_ARGS% -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    "%PY_EXE%" %PY_ARGS% -m pip install -r "%ROOT%\requirements.txt"
    if errorlevel 1 (
        echo [HATA] Bagimlilik kurulumu basarisiz oldu!
        pause
        exit /b 1
    )
) else (
    echo [OK] Python ve CUDA PyTorch hazir.
)

:find_model
REM 2. Locate standalone 67.69 GB VE8 model (single .ve8 OR 4 HF shards .part00..03.ve8)
set "MODEL_DIR="
call :check_model_dir "%ROOT%\ve8_480b_1bit"
if not defined MODEL_DIR call :check_model_dir "%ROOT%"
if not defined MODEL_DIR call :check_model_dir "C:\model_lab\ve8_480b_1bit"

if not defined MODEL_DIR (
    set "MODEL_DIR=%ROOT%\ve8_480b_1bit"
    echo.
    echo [2/3] 67.69 GB model dosyalari bulunamadi — Hugging Face'ten otomatik indiriliyor...
    echo       Kaynak: https://huggingface.co/vural6634/Qwen3-Coder-480B-VE8-1Bit-VuralAI-Mod
    echo       Hedef : !MODEL_DIR!
    echo       (Indirme yarida kalirsa tekrar tikladiginizda kaldigi yerden devam eder.)
    echo.
    "%PY_EXE%" %PY_ARGS% "%ROOT%\download_model.py" --out-dir "!MODEL_DIR!"
    if errorlevel 1 (
        echo [HATA] Model indirme tamamlanamadi! Internet baglantinizi ve disk alaninizi (~70 GB) kontrol edin.
        pause
        exit /b 1
    )
) else (
    echo [OK] 67.69 GB VE8 model bulundu: !MODEL_DIR!
)

REM 3. Launch VuralAI V5.5 Ultra OpenAI API + Dark Web Chat UI and auto-open browser
echo.
echo [3/3] VuralAI Mod V5.5 Ultra motoru baslatiliyor (~11 saniye)...
echo       Hazir oldugunda tarayicinizda http://127.0.0.1:8091 otomatik acilacaktir!
echo.
"%PY_EXE%" %PY_ARGS% "%ROOT%\vuralai_e8_480b_engine.py" --serve --port 8091 --top-k 4 --open-browser --model-dir "!MODEL_DIR!"
echo.
pause
exit /b 0

:check_model_dir
set "CAND=%~1"
if not exist "%CAND%\qwen3_480b_e8_1bit.meta.json" exit /b 0
if not exist "%CAND%\qwen3_480b_e8_1bit.core.pt" exit /b 0
if exist "%CAND%\qwen3_480b_e8_1bit.ve8" (
    set "MODEL_DIR=%CAND%"
    exit /b 0
)
if exist "%CAND%\qwen3_480b_e8_1bit.part00.ve8" (
    if exist "%CAND%\qwen3_480b_e8_1bit.part01.ve8" (
        if exist "%CAND%\qwen3_480b_e8_1bit.part02.ve8" (
            if exist "%CAND%\qwen3_480b_e8_1bit.part03.ve8" (
                set "MODEL_DIR=%CAND%"
            )
        )
    )
)
exit /b 0
