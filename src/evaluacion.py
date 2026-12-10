"""Evaluación (test) común a TODOS los agentes: aleatorio, heurístico, Q-learning, DQN y PPO.

Todos se evalúan exactamente igual: los mismos episodios, con las mismas semillas de test (y por tanto
las mismas salidas), sin explorar y sin aprender. Así la comparación es justa.

Uso:
    from src.evaluacion import evaluar, resumir, guardar
    filas = evaluar(env, agente.elegir_accion, episodios=100, semilla_inicial=10000)
    resumen = resumir(filas)
    guardar(filas, resumen, "results/baselines", "heuristico")
"""
import json
import os

import numpy as np
import pandas as pd

from src.envs.tramo_wrapper import FPS


def evaluar(env, politica, episodios: int = 100, semilla_inicial: int = 10_000) -> list[dict]:
    """Juega 'episodios' episodios con la política (función observación -> acción).

    El episodio i usa la semilla semilla_inicial + i, que fija la variación de la salida del coche.
    Devuelve una fila (diccionario) por episodio con lo ocurrido.
    """
    filas = []
    for i in range(episodios):
        semilla = semilla_inicial + i
        obs, info = env.reset(seed=semilla)
        suma_velocidad, terminado = 0.0, False
        while not terminado:
            obs, _, terminated, truncated, info = env.step(politica(obs))
            suma_velocidad += info["velocidad"]
            terminado = terminated or truncated
        filas.append({
            "episodio": i,
            "semilla": semilla,
            "retorno": info["retorno"],
            "motivo_fin": info["motivo_fin"],
            "llega_meta": info["llega_meta"],
            "tiempo_s": info["tiempo_s"],
            "pasos": info["pasos"],
            "casillas_pisadas": info["casillas_pisadas"],
            "salidas_pista": info["salidas_pista"],
            "tiempo_fuera_s": info["frames_fuera_total"] / FPS,
            "velocidad_media": suma_velocidad / info["pasos"],
        })
    return filas


def resumir(filas: list[dict]) -> dict:
    """Métricas de la tabla final a partir de las filas de evaluar()."""
    df = pd.DataFrame(filas)
    exitos = df[df["llega_meta"]]
    resumen = {
        "episodios": len(df),
        "retorno_media": float(df["retorno"].mean()),
        "retorno_std": float(df["retorno"].std(ddof=0)),
        "tasa_exito": float(df["llega_meta"].mean()),
        # el tiempo hasta la meta solo tiene sentido en los episodios que llegan
        "tiempo_meta_media": float(exitos["tiempo_s"].mean()) if len(exitos) else None,
        "tiempo_meta_std": float(exitos["tiempo_s"].std(ddof=0)) if len(exitos) else None,
        "casillas_media": float(df["casillas_pisadas"].mean()),
        "salidas_pista_media": float(df["salidas_pista"].mean()),
        "velocidad_media": float(df["velocidad_media"].mean()),
        "motivos_fin": {k: int(v) for k, v in df["motivo_fin"].value_counts().items()},
    }
    return resumen


def guardar(filas: list[dict], resumen: dict, carpeta: str, nombre: str) -> None:
    """Datos crudos (un CSV con una fila por episodio) y resumen (JSON)."""
    os.makedirs(carpeta, exist_ok=True)
    pd.DataFrame(filas).to_csv(os.path.join(carpeta, f"{nombre}_episodios.csv"), index=False)
    with open(os.path.join(carpeta, f"{nombre}_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)


def imprimir(nombre: str, resumen: dict) -> None:
    r = resumen
    tiempo = (f"{r['tiempo_meta_media']:5.2f} ± {r['tiempo_meta_std']:4.2f} s"
              if r["tiempo_meta_media"] is not None else "      -       ")
    print(f"{nombre:12s} | retorno {r['retorno_media']:8.1f} ± {r['retorno_std']:6.1f} | "
          f"éxito {r['tasa_exito']:6.1%} | tiempo a meta {tiempo} | casillas {r['casillas_media']:5.1f} | "
          f"salidas {r['salidas_pista_media']:4.2f} | vel. media {r['velocidad_media']:5.1f}")
    print(f"{'':12s}   motivos de fin: {r['motivos_fin']}")
