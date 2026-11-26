"""Conduce CarRacing a mano con las MISMAS 5 acciones discretas que usará el agente.

Controles (solo se aplica una acción por frame, igual que el agente):
    Flecha arriba   -> 3 gas (0.2)
    Flecha abajo    -> 4 freno (0.8)
    Flecha izquierda-> 2 izquierda
    Flecha derecha  -> 1 derecha
    Ninguna         -> 0 nada
    Si pulsas varias a la vez, manda: freno > giro > gas.
    R = reiniciar el mismo circuito · ESC = salir

Por la terminal se muestran la acción, la velocidad, las casillas recorridas y si el coche
está fuera de la pista (ninguna rueda sobre una casilla). La recompensa que se muestra es la
ORIGINAL de CarRacing: la nuestra llegará con el wrapper de la fase 1.

Uso:  python scripts/conducir_manual.py            (circuito de la semilla 0)
      python scripts/conducir_manual.py --seed 7   (otro circuito)
"""
import argparse

import gymnasium as gym
import numpy as np
import pygame

NOMBRES = {0: "nada", 1: "derecha", 2: "izquierda", 3: "gas", 4: "freno"}


def leer_accion() -> int:
    teclas = pygame.key.get_pressed()
    if teclas[pygame.K_DOWN]:
        return 4
    if teclas[pygame.K_LEFT]:
        return 2
    if teclas[pygame.K_RIGHT]:
        return 1
    if teclas[pygame.K_UP]:
        return 3
    return 0


def estado_coche(env) -> tuple[float, int, int, bool]:
    """Velocidad, casillas recorridas, casillas totales y si está fuera de pista."""
    base = env.unwrapped
    vx, vy = base.car.hull.linearVelocity
    velocidad = float(np.hypot(vx, vy))
    fuera = all(len(rueda.tiles) == 0 for rueda in base.car.wheels)
    return velocidad, base.tile_visited_count, len(base.track), fuera


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="semilla del circuito")
    args = parser.parse_args()

    env = gym.make("CarRacing-v3", continuous=False, render_mode="human")
    salir = False
    while not salir:
        env.reset(seed=args.seed)
        retorno, frame, reiniciar = 0.0, 0, False
        estaba_fuera = False
        while True:
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    salir = True
                if evento.type == pygame.KEYDOWN and evento.key == pygame.K_ESCAPE:
                    salir = True
                if evento.type == pygame.KEYDOWN and evento.key == pygame.K_r:
                    reiniciar = True

            accion = leer_accion()
            _, r, terminated, truncated, _ = env.step(accion)
            retorno += r
            frame += 1

            velocidad, casillas, total, fuera = estado_coche(env)
            if fuera and not estaba_fuera:
                print(f"  >>> FUERA DE PISTA en el frame {frame}")
            estaba_fuera = fuera
            if frame % 25 == 0 or terminated or truncated:
                print(f"frame {frame:4d} | acción {accion} ({NOMBRES[accion]:9s}) | "
                      f"velocidad {velocidad:6.1f} | casillas {casillas:3d}/{total} | "
                      f"recompensa original {retorno:+7.1f}")

            if terminated or truncated or reiniciar or salir:
                print("--- fin del episodio ---\n")
                break
    env.close()


if __name__ == "__main__":
    main()
