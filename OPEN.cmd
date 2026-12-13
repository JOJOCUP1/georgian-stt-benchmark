@echo off
setlocal
cd /d "%~dp0"
where code >nul 2>nul
if errorlevel 1 (
 explorer.exe "%~dp0."
) else (
 call code .
)
if errorlevel 1 pause
