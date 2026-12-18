"""Mide cuántos frames por segundo simula CarRacing en este equipo (sin dibujar en pantalla).

Uso:  python scripts/comprobar_scripts/medir_velocidad.py
"""
import time

import gymnasium as gym

N = 3000  # frames a simular

env = gym.make("CarRacing-v3", continuous=False)
env.reset(seed=0)
env.action_space.seed(0)

t0 = time.perf_counter()
for _ in range(N):
    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    if terminated or truncated:
        env.reset()
dt = time.perf_counter() - t0
env.close()

print(f"{N} frames en {dt:.1f} s -> {N / dt:.0f} frames/s")
print(f"Con frame-skip 4 -> {N / dt / 4:.0f} decisiones del agente/s")
