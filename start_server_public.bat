@echo off
setlocal EnableDelayedExpansion

echo.
echo  ================================================
echo   CombPredict - Server + Public ngrok Tunnel
echo  ================================================
echo.

:: --- Kill anything on port 8080 ---
echo [*] Checking port 8080...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8080 " 2^>nul') do (
    echo [*] Killing PID %%a on port 8080
    taskkill /F /PID %%a >nul 2>&1
)

:: --- Kill existing ngrok ---
taskkill /F /IM ngrok.exe >nul 2>&1

:: --- Locate Git Bash wrapper ---
set "BASH_EXE="
if exist "C:\Program Files\Git\bin\bash.exe" (
    set "BASH_EXE=C:\Program Files\Git\bin\bash.exe"
) else if exist "C:\Program Files (x86)\Git\bin\bash.exe" (
    set "BASH_EXE=C:\Program Files (x86)\Git\bin\bash.exe"
)
if not defined BASH_EXE (
    echo [!] Git Bash not found. Install Git for Windows.
    pause
    exit /b 1
)

:: --- Locate ngrok ---
set "NGROK_EXE="
if exist "C:\Users\%USERNAME%\AppData\Local\Microsoft\WinGet\Packages\Ngrok.Ngrok_Microsoft.Winget.Source_8wekyb3d8bbwe\ngrok.exe" (
    set "NGROK_EXE=C:\Users\%USERNAME%\AppData\Local\Microsoft\WinGet\Packages\Ngrok.Ngrok_Microsoft.Winget.Source_8wekyb3d8bbwe\ngrok.exe"
)
if not defined NGROK_EXE (
    where ngrok >nul 2>&1 && set "NGROK_EXE=ngrok"
)

echo.
echo [*] Starting Flask server...
set PORT=8080
start "CombPredict Flask" /B "%BASH_EXE%" "%~dp0MTLSynergy_GUI\run1.sh"

:: --- Wait for port to open ---
echo [*] Waiting for Flask to be ready...
set /a WAIT_COUNT=0
:WAIT
netstat -aon 2>nul | findstr ":8080 " >nul 2>&1
if errorlevel 1 (
    set /a WAIT_COUNT+=1
    if !WAIT_COUNT! gtr 60 (
        echo [!] Flask did not start within 60 seconds.
        pause
        exit /b 1
    )
    ping -n 2 127.0.0.1 >nul
    goto WAIT
)

echo [*] Flask is up.
echo.

if not defined NGROK_EXE (
    echo [!] ngrok not found. Server is only accessible locally at http://localhost:8080
    pause
    exit /b 0
)

echo  ------------------------------------------------
echo   Flask:  http://localhost:8080
echo   Public: https://tattoo-residual-feminism.ngrok-free.dev
echo  ------------------------------------------------
echo.
echo [*] Starting ngrok tunnel (Ctrl+C in the ngrok window to stop)...
echo.

"%NGROK_EXE%" http --url=tattoo-residual-feminism.ngrok-free.dev 8080
