@echo off
REM cola_C
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  PPO s0 =====
.venv\Scripts\python.exe scripts\ppo_train.py --config configs\ppo.yaml --seed 0 --nombre final\s0
echo.
echo ===== %date% %time%  PPO s1 =====
.venv\Scripts\python.exe scripts\ppo_train.py --config configs\ppo.yaml --seed 1 --nombre final\s1
echo.
echo ===== %date% %time%  PPO s2 =====
.venv\Scripts\python.exe scripts\ppo_train.py --config configs\ppo.yaml --seed 2 --nombre final\s2
echo.
echo ===== %date% %time%  PPO s3 =====
.venv\Scripts\python.exe scripts\ppo_train.py --config configs\ppo.yaml --seed 3 --nombre final\s3
echo.
echo ===== %date% %time%  PPO s4 =====
.venv\Scripts\python.exe scripts\ppo_train.py --config configs\ppo.yaml --seed 4 --nombre final\s4
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
