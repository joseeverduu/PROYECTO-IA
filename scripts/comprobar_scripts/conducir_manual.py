"""Conduce CarRacing a mano, en nuestro tramo, con las MISMAS 5 acciones discretas que usará el agente.

Por defecto lee el tramo de configs/tramo.yaml (semilla, casilla de inicio K y de meta M) y coloca
el coche, parado, en la casilla K.

Controles (solo se aplica una acción por frame, igual que el agente):
    Flecha arriba    -> 3 gas (0.2)
    Flecha abajo     -> 4 freno (0.8)
    Flecha izquierda -> 2 izquierda
    Flecha derecha   -> 1 derecha
    Ninguna          -> 0 nada
    Si pulsas varias a la vez, manda: freno > giro > gas.
    R = reiniciar el tramo · ESC = salir

Por la terminal se muestran la casilla en la que estás, la velocidad, las casillas del tramo pisadas
y los avisos de salida de pista. El episodio acaba al llegar a la meta M (como el agente, la meta
solo cuenta con al menos el 90 % de las casillas del tramo pisadas). Aquí NO se aplica todavía
nuestra recompensa ni el fin por estar 1,5 s fuera: eso llega con el wrapper de la fase 1.

Uso:  python scripts/comprobar_scripts/conducir_manual.py                                  (tramo de configs/tramo.yaml)
      python scripts/comprobar_scripts/conducir_manual.py --seed 7 --inicio 0 --meta 60    (otro tramo, sin tocar el YAML)
"""
import argparse

import gymnasium as gym
import numpy as np
import pygame
import yaml
from gymnasium.envs.box2d.car_dynamics import Car

NOMBRES = {0: "nada", 1: "derecha", 2: "izquierda", 3: "gas", 4: "freno"}
FPS = 50                 # frames por segundo de CarRacing
PORCENTAJE_META = 0.90   # fracción mínima de casillas del tramo pisadas para que la meta cuente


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


def leer_tramo(args) -> tuple[int, int, int]:
    """Semilla, inicio y meta: del YAML, salvo los que se indiquen en la terminal."""
    with open(args.config, encoding="utf-8") as f:
        circuito = yaml.safe_load(f)["circuito"]
    semilla = args.seed if args.seed is not None else circuito["semilla"]
    inicio = args.inicio if args.inicio is not None else circuito["inicio"]
    meta = args.meta if args.meta is not None else circuito["meta"]
    return semilla, inicio, meta


def colocar_coche(env, casilla: int) -> None:
    """Quita el coche de la salida estándar y lo pone, parado, en la casilla indicada."""
    base = env.unwrapped
    base.car.destroy()
    base.car = Car(base.world, *base.track[casilla][1:4])   # (ángulo, x, y) de esa casilla


def casillas_bajo_ruedas(env) -> set[int]:
    """Índices de las casillas que tocan ahora mismo las ruedas (vacío = fuera de pista)."""
    return {casilla.idx for rueda in env.unwrapped.car.wheels for casilla in rueda.tiles}


def casilla_mas_cercana(env, centros: np.ndarray) -> int:
    x, y = env.unwrapped.car.hull.position
    return int(np.argmin((centros[:, 0] - x) ** 2 + (centros[:, 1] - y) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Conducir a mano en nuestro tramo de CarRacing.")
    parser.add_argument("--config", default="configs/tramo.yaml", help="fichero YAML del tramo")
    parser.add_argument("--seed", type=int, default=None, help="semilla del circuito (sustituye a la del YAML)")
    parser.add_argument("--inicio", type=int, default=None, help="casilla de inicio K (sustituye a la del YAML)")
    parser.add_argument("--meta", type=int, default=None, help="casilla de meta M (sustituye a la del YAML)")
    args = parser.parse_args()

    semilla, inicio, meta = leer_tramo(args)
    tramo = set(range(inicio, meta + 1))
    minimo_meta = int(np.ceil(PORCENTAJE_META * len(tramo)))
    print(f"Tramo: semilla {semilla}, casillas {inicio} -> {meta} ({len(tramo)} casillas; "
          f"la meta cuenta con al menos {minimo_meta} pisadas)\n")

    # Límite de tiempo amplio para conducir a mano (el del agente se fijará en el wrapper).
    env = gym.make("CarRacing-v3", continuous=False, render_mode="human", max_episode_steps=5000)
    salir = False
    while not salir:
        env.reset(seed=semilla)
        colocar_coche(env, inicio)
        centros = np.array([c[2:4] for c in env.unwrapped.track])
        pisadas: set[int] = set()
        frame, frames_fuera, salidas = 0, 0, 0
        estaba_fuera, reiniciar = False, False

        while True:
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    salir = True
                if evento.type == pygame.KEYDOWN and evento.key == pygame.K_ESCAPE:
                    salir = True
                if evento.type == pygame.KEYDOWN and evento.key == pygame.K_r:
                    reiniciar = True

            accion = leer_accion()
            _, _, terminated, truncated, _ = env.step(accion)
            frame += 1

            bajo_ruedas = casillas_bajo_ruedas(env)
            pisadas |= bajo_ruedas & tramo
            fuera = len(bajo_ruedas) == 0
            if fuera:
                frames_fuera += 1
            if fuera and not estaba_fuera:
                salidas += 1
                print(f"  >>> FUERA DE PISTA en el frame {frame}")
            if not fuera and estaba_fuera:
                print(f"  <<< de vuelta en la pista en el frame {frame}")
            estaba_fuera = fuera

            vx, vy = env.unwrapped.car.hull.linearVelocity
            velocidad = float(np.hypot(vx, vy))
            if frame % 25 == 0:
                print(f"t {frame / FPS:5.1f} s | acción {accion} ({NOMBRES[accion]:9s}) | "
                      f"casilla {casilla_mas_cercana(env, centros):3d} | velocidad {velocidad:5.1f} | "
                      f"tramo pisado {len(pisadas):2d}/{len(tramo)}")

            en_meta = meta in bajo_ruedas
            if en_meta:
                if len(pisadas) >= minimo_meta:
                    print(f"\n*** META en {frame / FPS:.2f} s | casillas pisadas {len(pisadas)}/{len(tramo)} | "
                          f"salidas de pista {salidas} | tiempo total fuera {frames_fuera / FPS:.2f} s ***")
                else:
                    print(f"\n--- Has llegado a la meta, pero NO cuenta: solo {len(pisadas)}/{len(tramo)} "
                          f"casillas pisadas (mínimo {minimo_meta}) ---")

            if en_meta or terminated or truncated or reiniciar or salir:
                if not salir:
                    print("--- fin del episodio: empieza otro intento desde la casilla de inicio ---\n")
                break
    env.close()


if __name__ == "__main__":
    main()

# python scripts\comprobar_scripts\conducir_manual.py --inicio 105 --meta 207
