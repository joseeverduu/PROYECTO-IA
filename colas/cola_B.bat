@echo off
REM cola_B
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  Comprobacion DQN lr 0.00005 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 0 --lr 0.00005 --nombre comprobacion\lr5e-05_s0
echo.
echo ===== %date% %time%  Comprobacion DQN copia cada 1000 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 0 --objetivo-cada 1000 --nombre comprobacion\c1000_s0
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
