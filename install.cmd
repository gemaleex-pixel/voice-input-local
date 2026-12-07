@echo off
chcp 65001 >nul
rem ==========================================================================
rem  Голосовой ввод — установка локального окружения.
rem  Никаких жёстких путей и прав администратора: всё создаётся в этой папке.
rem
rem  install.cmd              обычная установка (CPU)
rem  install.cmd --cuda       установка с пакетами CUDA 12 для GPU (~3 ГБ)
rem  install.cmd --shortcut   плюс ярлык на рабочем столе
rem  install.cmd --check      только проверка, без изменений
rem ==========================================================================
setlocal EnableExtensions
set "HERE=%~dp0"
cd /d "%HERE%"

set "MODE=install"
set "WITH_CUDA=0"
set "MAKE_SHORTCUT=0"

:parse
if "%~1"=="" goto after_parse
if /i "%~1"=="--check" set "MODE=check"
if /i "%~1"=="--cuda" set "WITH_CUDA=1"
if /i "%~1"=="--shortcut" set "MAKE_SHORTCUT=1"
shift
goto parse

:after_parse
echo ============================================================
echo  Голосовой ввод: установка локального окружения
echo  Папка: %HERE%
echo ============================================================

call :find_python
if errorlevel 1 goto no_python

echo [1/5] Python: %PYCMD%
%PYCMD% -c "import sys;print('      версия', sys.version.split()[0], '| 64 бит' if sys.maxsize>2**32 else '| 32 бит')"
%PYCMD% -c "import sys;sys.exit(0 if sys.version_info>=(3,9) else 1)"
if errorlevel 1 goto old_python
%PYCMD% -c "import sys;sys.exit(0 if sys.maxsize>2**32 else 1)"
if errorlevel 1 goto x86_python

if "%MODE%"=="check" goto check_only

if exist "%HERE%.venv\Scripts\python.exe" goto venv_ready
echo [2/5] Создаю окружение .venv ...
%PYCMD% -m venv "%HERE%.venv"
if errorlevel 1 goto venv_failed
goto venv_ready

:venv_ready
echo [2/5] Окружение .venv готово.

echo [3/5] Ставлю зависимости (нужен доступ в интернет) ...
set "REQ=%HERE%requirements.txt"
if "%WITH_CUDA%"=="1" set "REQ=%HERE%requirements-cuda.txt"
"%HERE%.venv\Scripts\python.exe" -m pip install --disable-pip-version-check --retries 2 --timeout 20 -r "%REQ%"
if errorlevel 1 goto pip_failed

echo [4/5] Конфигурация ...
if exist "%HERE%config.json" goto cfg_ready
copy /y "%HERE%config.example.json" "%HERE%config.json" >nul
echo       создан config.json из config.example.json

:cfg_ready
echo [5/5] Самопроверка ...
"%HERE%.venv\Scripts\python.exe" "%HERE%selfcheck.py"
if errorlevel 3 goto check_failed
if errorlevel 2 goto check_warnings
if errorlevel 1 goto check_failed
goto check_passed
:check_warnings
echo Самопроверка завершилась с предупреждениями; проверьте сообщения выше.
:check_passed
echo.
if "%MAKE_SHORTCUT%"=="1" call :make_shortcut

echo ============================================================
echo  Готово. Дальше:
echo   1. запустите start.cmd (или ярлык на рабочем столе);
echo   2. при первом запуске скачивается модель (нужен интернет);
echo   3. удерживайте F8 и говорите, отпустите — текст вставится.
echo  Кнопка, модель и микрофон меняются в окне через шестерёнку.
echo  Журнал и настройки лежат в папке программы (см. README.md).
echo ============================================================
exit /b 0

rem ------------------------------------------------------------------ проверка
:check_only
echo [--check] изменения не вносятся.
if exist "%HERE%.venv\Scripts\python.exe" (echo       .venv: есть) else (echo       .venv: НЕТ, нужен запуск install.cmd)
if exist "%HERE%config.json" (echo       config.json: есть) else (echo       config.json: появится при первом запуске)
if exist "%HERE%.venv\Scripts\python.exe" goto check_selfcheck
exit /b 0

:check_selfcheck
echo --- самопроверка ---
"%HERE%.venv\Scripts\python.exe" "%HERE%selfcheck.py"
exit /b %errorlevel%

rem ------------------------------------------------------------------ ярлык
:make_shortcut
powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%tools\make_shortcut.ps1" -AppDir "%HERE%"
if errorlevel 1 echo       ярлык не создан (сообщение выше)
exit /b 0

rem ------------------------------------------------------------------ Python
:find_python
set "PYCMD="
for %%V in (3.11 3.12 3.13) do call :try_py %%V
if defined PYCMD exit /b 0
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PYCMD=py -3"
if defined PYCMD exit /b 0
python -c "import sys" >nul 2>nul
if not errorlevel 1 set "PYCMD=python"
if defined PYCMD exit /b 0
exit /b 1

:try_py
if defined PYCMD exit /b 0
py -%1 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PYCMD=py -%1"
exit /b 0

rem ------------------------------------------------------------------ ошибки
:no_python
echo [ОШИБКА] Python 3.11+ не найден.
echo Поставьте Python 3.11 x64 с python.org и включите "Add python.exe to PATH".
echo Без интернета установка невозможна: зависимости качаются с pypi.org.
exit /b 1

:old_python
echo [ОШИБКА] нужен Python 3.9 или новее, рекомендуется 3.11 x64.
exit /b 1

:x86_python
echo [ОШИБКА] найден 32-битный Python. Нужен 64-битный: на 32-битном нет колёс ctranslate2.
exit /b 1

:venv_failed
echo [ОШИБКА] не удалось создать .venv в "%HERE%".
echo Проверьте права на папку и свободное место.
exit /b 1

:pip_failed
echo [ОШИБКА] не удалось установить зависимости.
echo Проверьте интернет и доступ к pypi.org, затем повторите install.cmd.
echo Уже скачанные пакеты повторно не качаются.
exit /b 1

:check_failed
echo [ОШИБКА] Самопроверка не пройдена. Установка не подтверждена.
exit /b 1
