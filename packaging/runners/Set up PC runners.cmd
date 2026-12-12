@echo off
rem Double-click to turn the PC's GitHub runners into self-restarting Windows services.
rem Runs setup-runner-services.ps1 as you first (it needs your gh sign-in), then it asks for admin.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-runner-services.ps1"
if errorlevel 1 pause
