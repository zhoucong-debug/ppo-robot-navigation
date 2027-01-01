@echo off
cd /d "%~dp0"
python exp3d\mac_demo.py
if errorlevel 1 pause
