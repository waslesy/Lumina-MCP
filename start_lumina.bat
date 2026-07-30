@echo off
setlocal
cd /d "%~dp0"
title Lumina MCP 2.0

where go >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Go 1.25 or newer is required.
    echo Install it from https://go.dev/dl/ and run this script again.
    pause
    exit /b 1
)

if not exist ".env" (
    copy /y ".env.example" ".env" >nul
    echo Created .env from .env.example. Edit it to change local settings.
)

set "LUMINA_WEB_ADDR=%LUMINA_ADDR%"
if not defined LUMINA_WEB_ADDR (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        if /i "%%A"=="LUMINA_ADDR" set "LUMINA_WEB_ADDR=%%B"
    )
)
if not defined LUMINA_WEB_ADDR set "LUMINA_WEB_ADDR=127.0.0.1:26212"

echo Building Lumina MCP 2.0 (the first build can take a little while)...
go build -o lumina.exe .
if errorlevel 1 (
    echo [ERROR] Build failed. Check the messages above.
    pause
    exit /b 1
)

echo Starting Lumina MCP 2.0...
start "Lumina MCP 2.0" "%~dp0lumina.exe"
timeout /t 2 /nobreak >nul
start "" "http://%LUMINA_WEB_ADDR%/"

echo.
echo Channel management: http://%LUMINA_WEB_ADDR%/
echo OpenAI API:        http://%LUMINA_WEB_ADDR%/v1
echo MCP endpoint:       http://%LUMINA_WEB_ADDR%/mcp
echo.
