@echo off
rem Double-click to turn the PC's GitHub runners into self-restarting Windows services.
rem It asks for administrator rights, then runs setup-runner-services.ps1 from the same folder.
powershell -NoProfile -Command "Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -ExecutionPolicy Bypass -NoExit -File \"%~dp0setup-runner-services.ps1\"'"
