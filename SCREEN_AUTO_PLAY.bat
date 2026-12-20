@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call "%~dp0run.bat" %*
exit /b %ERRORLEVEL%
