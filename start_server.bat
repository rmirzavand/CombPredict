@echo off
setlocal EnableDelayedExpansion

echo.
echo  ================================================
echo   CombPredict GUI - Network Server Launcher
echo  ================================================
echo.

:: --- Kill anything on port 8080 ---
echo [*] Checking port 8080...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8080 " 2^>nul') do (
    echo [*] Killing PID %%a on port 8080
    taskkill /F /PID %%a >nul 2>&1
)

:: --- Locate Git Bash wrapper (NOT raw bash) ---
:: We need bin\bash.exe, which sets up the unix PATH (dirname, etc.)
:: The usr\bin\bash.exe is the raw binary and lacks the standard tools.
set "BASH_EXE="
if exist "C:\Program Files\Git\bin\bash.exe" (
    set "BASH_EXE=C:\Program Files\Git\bin\bash.exe"
) else if exist "C:\Program Files (x86)\Git\bin\bash.exe" (
    set "BASH_EXE=C:\Program Files (x86)\Git\bin\bash.exe"
)
if not defined BASH_EXE (
    echo [!] Could not find Git Bash at "C:\Program Files\Git\bin\bash.exe".
    echo [!] Install Git for Windows from https://git-scm.com/download/win
    pause
    exit /b 1
)

echo.
echo [*] Starting Flask server via %BASH_EXE%
set PORT=8080
start "CombPredict Flask" /B "%BASH_EXE%" "%~dp0MTLSynergy_GUI\run1.sh"

:: --- Wait for port to open ---
echo [*] Waiting for server to be ready...
set /a WAIT_COUNT=0
:WAIT
netstat -aon 2>nul | findstr ":8080 " >nul 2>&1
if errorlevel 1 (
    set /a WAIT_COUNT+=1
    if !WAIT_COUNT! gtr 60 (
        echo [!] Server did not start within 60 seconds.
        pause
        exit /b 1
    )
    ping -n 2 127.0.0.1 >nul
    goto WAIT
)

echo.
echo  ------------------------------------------------
echo   Server is running
echo   Local:   http://localhost:8080
echo  ------------------------------------------------
echo.
echo [*] Press Ctrl+C or close this window to stop the server.
echo.

:: Keep window open so the server keeps running
pause >nul
