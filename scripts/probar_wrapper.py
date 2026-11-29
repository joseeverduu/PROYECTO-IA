"""Comprueba que el wrapper del tramo hace lo que debe.

Uso:  python scripts/probar_wrapper.py          (comprobaciones automáticas)
      python scripts/probar_wrapper.py --ver    (además, ver al controlador manual recorrer el tramo)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.heuristico import GAS, IZQUIERDA, NADA, ControladorHeuristico  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402

CONFIG = cargar_config()


def comprobar(condicion: bool, mensaje: str) -> None:
    print(f"  [{'OK' if condicion else 'FALLO'}] {mensaje}")
    if not condicion:
        raise SystemExit("Alguna comprobación ha fallado.")


def jugar(env, politica, max_pasos=10_000):
    """Juega un episodio completo con una política (función obs -> acción)."""
    obs, info = env.reset()
    pisadas_iniciales = info["casillas_pisadas"]
    retorno = 0.0
    for _ in range(max_pasos):
        obs, r, terminated, truncated, info = env.step(politica(obs))
        retorno += r
        if terminated or truncated:
            break
    return retorno, info, pisadas_iniciales, terminated, truncated


def retorno_esperado(info, pisadas_iniciales) -> float:
    """Recalcula el retorno a partir de lo ocurrido en el episodio, con las reglas del YAML."""
    r = CONFIG["recompensa"]
    total = (r["por_frame"] * info["frames"]
             + r["por_casilla_nueva"] * (info["casillas_pisadas"] - pisadas_iniciales)
             + r["por_frame_fuera"] * info["frames_fuera_total"])
    if info["motivo_fin"] in ("fuera_pista", "fuera_mapa"):
        total += r["por_salida"]
    if info["motivo_fin"] == "meta":
        total += r["por_meta"]
    return total


def pruebas() -> None:
    c = CONFIG["circuito"]
    print(f"Tramo: semilla {c['semilla']}, casillas {c['inicio']} -> {c['meta']}\n")

    print("1) Reinicio")
    env_c = crear_entorno(CONFIG, observacion="caracteristicas")
    env_i = crear_entorno(CONFIG, observacion="imagen")
    obs_c, info = env_c.reset()
    obs_i, _ = env_i.reset()
    comprobar(obs_i.shape == (4, 84, 84) and obs_i.dtype == np.uint8, f"imagen: {obs_i.shape} {obs_i.dtype}")
    comprobar(obs_c.shape == (4,) and obs_c.dtype == np.float32, f"características: {obs_c.shape} {obs_c.dtype}")
    comprobar(env_c.idx_cercana == c["inicio"], f"el coche aparece en la casilla de inicio ({env_c.idx_cercana})")
    comprobar(info["velocidad"] == 0.0, "el coche empieza parado")
    comprobar(abs(obs_c[0]) < 0.1, f"y centrado en la pista (lateral = {obs_c[0]:.3f})")
    obs_c2, _ = env_c.reset()
    comprobar(np.array_equal(obs_c, obs_c2), "dos reinicios dan exactamente el mismo estado")

    print("\n2) Solo gas: se sale en la primera curva")
    retorno, info, ini, term, trunc = jugar(env_c, lambda o: GAS)
    comprobar(term and info["motivo_fin"] == "fuera_pista", f"termina por '{info['motivo_fin']}'")
    comprobar(info["frames_fuera_total"] == CONFIG["episodio"]["frames_fuera_max"],
              f"tras {info['frames_fuera_total']} frames seguidos fuera (1,5 s)")
    comprobar(np.isclose(retorno, retorno_esperado(info, ini)),
              f"retorno {retorno:.1f} = recalculado con las reglas {retorno_esperado(info, ini):.1f}")

    print("\n3) Quedarse parado: se trunca por tiempo")
    retorno, info, ini, term, trunc = jugar(env_c, lambda o: NADA)
    comprobar(trunc and not term and info["motivo_fin"] == "tiempo",
              f"truncado ('{info['motivo_fin']}') a los {info['pasos']} pasos ({info['tiempo_s']:.0f} s)")
    comprobar(np.isclose(retorno, retorno_esperado(info, ini)), f"retorno {retorno:.1f} (solo penalización por tiempo)")

    print("\n4) Controlador manual: llega a la meta")
    controlador = ControladorHeuristico()
    retorno, info, ini, term, trunc = jugar(env_c, controlador.elegir_accion)
    comprobar(term and info["llega_meta"], f"termina por '{info['motivo_fin']}' en {info['tiempo_s']:.2f} s")
    comprobar(info["casillas_pisadas"] >= env_c.minimo_meta,
              f"con {info['casillas_pisadas']}/{info['casillas_tramo']} casillas pisadas (mínimo {env_c.minimo_meta})")
    comprobar(np.isclose(retorno, retorno_esperado(info, ini)),
              f"retorno {retorno:.1f} = recalculado {retorno_esperado(info, ini):.1f} (incluye +300 de meta)")

    print("\n5) Optimización del dibujo: no cambia nada")
    env_normal = crear_entorno(CONFIG, observacion="imagen", optimizar_render=False)
    acciones = [GAS] * 25 + [IZQUIERDA] * 5 + [GAS] * 10 + [NADA] * 5
    obs_a, _ = env_i.reset()
    obs_b, _ = env_normal.reset()
    iguales = np.array_equal(obs_a, obs_b)
    for a in acciones:
        obs_a, ra, *_ = env_i.step(a)
        obs_b, rb, *_ = env_normal.step(a)
        iguales &= np.array_equal(obs_a, obs_b) and ra == rb
    comprobar(iguales, f"mismas imágenes y recompensas en {len(acciones)} pasos con y sin optimizar")

    print("\n6) Velocidad")
    for nombre, env in (("imagen", env_i), ("caracteristicas", env_c)):
        env.reset()
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < 3:
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            n += 1
            if term or trunc:
                env.reset()
        print(f"  {nombre:16s}: {n / (time.perf_counter() - t0):6.0f} pasos/s")


def ver() -> None:
    """Muestra al controlador manual recorriendo el tramo en una ventana."""
    env = crear_entorno(CONFIG, observacion="caracteristicas", render_mode="human")
    controlador = ControladorHeuristico()
    retorno, info, *_ = jugar(env, controlador.elegir_accion)
    print(f"\nControlador manual: {info['motivo_fin']} en {info['tiempo_s']:.2f} s, retorno {retorno:.1f}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probar el wrapper del tramo.")
    parser.add_argument("--ver", action="store_true", help="ver al controlador manual en una ventana")
    args = parser.parse_args()
    pruebas()
    if args.ver:
        ver()
