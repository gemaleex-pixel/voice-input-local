@echo off
chcp 65001 >nul
rem ==========================================================================
rem  Голосовой ввод — переносимый запуск без окна консоли.
rem  Никаких жёстких путей: всё считается от папки этого файла.
rem  Сначала берётся окружение .venv рядом с программой, затем системный
rem  Python 3.11+ (pythonw.exe). Полная установка — install.cmd.
rem  Диагностика без запуска приложения:  set VOICEINPUT_LAUNCH_DIAG=1
rem ==========================================================================
setlocal EnableExtensions
set "HERE=%~dp0"
set "APP=%HERE%app.py"
set "PYW=%HERE%.venv\Scripts\pythonw.exe"

if defined VOICEINPUT_LAUNCH_DIAG goto :diag

if not exist "%APP%" (
  echo [ОШИБКА] рядом с start.cmd нет app.py: "%APP%"
  pause
  exit /b 1
)

if exist "%PYW%" (
  start "" "%PYW%" "%APP%"
  exit /b 0
)

rem Окружения .venv нет — пробуем системный Python через launcher py
where pyw >nul 2>nul
if not errorlevel 1 (
  start "" pyw -3 "%APP%"
  exit /b 0
)
where pythonw >nul 2>nul
if not errorlevel 1 (
  start "" pythonw "%APP%"
  exit /b 0
)

echo [ОШИБКА] не найден Python 3.11+ для Windows x64 (pythonw.exe).
echo Запустите install.cmd или установите Python 3.11 x64 с python.org
echo и включите при установке пункт "Add python.exe to PATH".
pause
exit /b 1

:diag
echo HERE=%HERE%
if exist "%APP%" (echo app=OK "%APP%") else (echo app=MISSING "%APP%")
if exist "%PYW%" (echo venv_pythonw=OK "%PYW%") else (echo venv_pythonw=NO "%PYW%")
echo --- найденные интерпретаторы ---
where pyw 2>nul
where pythonw 2>nul
where py 2>nul
where python 2>nul
exit /b 0
