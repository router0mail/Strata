@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title Two-card probe
set "LOG=%~dp0probe-log.txt"
if not exist rshm_probe_amd.exe (echo Please unpack the whole zip into a folder first, then start RUN-ME.bat there.& pause & exit /b 1)
(echo probe log, version 1) > "%LOG%" 2>nul
if not exist "%LOG%" (echo This folder cannot be written to. Please unpack the zip somewhere else, for example on the desktop.& pause & exit /b 1)
echo.
echo  This checks how an NVIDIA and an AMD card in one PC can share a small block of memory.
echo  It installs nothing and changes nothing. It takes one to two minutes. Please close games first.
echo.
set "NV=1" & set "AMD=1"

echo  [1/4] Looking for the cards ...
call :log "== NVIDIA card"
rshm_probe_nvidia.exe info >> "%LOG%" 2>&1 || set "NV=0"
call :log "== AMD card"
rshm_probe_amd.exe info >> "%LOG%" 2>&1 || set "AMD=0"
if "!NV!"=="0" echo        No usable NVIDIA card was found.
if "!AMD!"=="0" echo        No usable AMD card was found.

echo  [2/4] Does each card accept the shared block ...
if "!NV!"=="1" (call :log "== check, NVIDIA" & rshm_probe_nvidia.exe check >> "%LOG%" 2>&1 && (echo        NVIDIA: yes) || (echo        NVIDIA: no - that is a useful answer too & set "NV=0"))
if "!AMD!"=="1" (call :log "== check, AMD" & rshm_probe_amd.exe check >> "%LOG%" 2>&1 && (echo        AMD: yes) || (echo        AMD: no - that is a useful answer too & set "AMD=0"))

echo  [3/4] NVIDIA leads, AMD helps ...
if "!AMD!"=="1" (call :pair nvidia amd) else (call :log "== NVIDIA leads, AMD helps: left out")
echo  [4/4] AMD leads, NVIDIA helps ...
if "!NV!"=="1" (call :pair amd nvidia) else (call :log "== AMD leads, NVIDIA helps: left out")

call :log "== end"
echo.
echo  Finished. Please send back this one file:
echo.
echo      %LOG%
echo.
echo  It holds the names of the cards, the Windows version and the measured times, nothing else.
echo  Also useful: did the screen flicker or go black at any moment?
echo.
pause
exit /b 0

:pair
call :log "== %1 leads, %2 helps"
set "ID=probe%RANDOM%%RANDOM%"
start "" /b cmd /c "rshm_probe_%2.exe serve !ID! > helper-%2.txt 2>&1"
rshm_probe_%1.exe lead !ID! >> "%LOG%" 2>&1 && (echo        done) || (echo        it stopped early, the log says why)
for /l %%i in (1,1,5) do (
  tasklist /fi "imagename eq rshm_probe_%2.exe" 2>nul | find /i "rshm_probe_%2.exe" >nul && ping -n 2 127.0.0.1 >nul
)
taskkill /f /im rshm_probe_%2.exe >nul 2>&1 && call :log "(the helper had to be ended)"
call :log "-- the helper's side"
type helper-%2.txt >> "%LOG%" 2>nul
del helper-%2.txt >nul 2>&1
exit /b 0

:log
echo %~1>> "%LOG%"
exit /b 0
