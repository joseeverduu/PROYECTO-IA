@echo off
REM cola_A
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  DQN s4 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 4 --nombre final\s4
echo.
echo ===== %date% %time%  Comprobacion DQN lr 0.00025 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 0 --lr 0.00025 --nombre sensibilidad\lr0.00025_s0
echo.
echo ===== %date% %time%  Comprobacion DQN copia cada 10000 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 0 --objetivo-cada 10000 --nombre sensibilidad\c10000_s0
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
