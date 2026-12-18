"""Resumen del experimento de generalización (lee los CSV que deja scripts/evaluacion_scripts/generalizacion.py).

Hay dos versiones del experimento, cada una en su carpeta de results/generalizacion/:
    final/   con el modelo del final del entreno (heurístico, Q-learning y PPO)
    best/    con el mejor modelo de cada semilla (Q-learning, DQN-MLP y DQN). El heurístico no se entrena y el
             modelo final de PPO ya es el mejor (100 % en validación): sus vueltas se leen de final/

Guarda en cada carpeta:
    tabla_generalizacion.csv     por método: tasa de éxito (media ± desviación entre sus 3 semillas),
                                 % de vuelta, retorno y tiempo de vuelta
    csv/circuitos_todos.csv      una fila por (agente, circuito): todos los agentes juntos
La figura (F6) y las tablas para la memoria (T3) salen de ahí con: python scripts/figuras_scripts/figuras.py F6 T3

Uso:  python scripts/evaluacion_scripts/generalizacion_resumen.py
"""
import glob
import os

import pandas as pd

CARPETA = "results/generalizacion"
METODOS = {"heuristico": "Heurístico", "qlearning": "Q-learning", "dqn_mlp": "DQN-MLP", "dqn": "DQN", "ppo": "PPO"}


def cargar(version: str) -> pd.DataFrame:
    rutas = glob.glob(os.path.join(CARPETA, version, "csv", "*.csv"))
    if version == "best":
        rutas += [r for m in ("heuristico", "ppo_s*") for r in glob.glob(os.path.join(CARPETA, "final", "csv", f"{m}.csv"))]
    tablas = []
    for ruta in sorted(rutas):
        nombre = os.path.basename(ruta)[:-4]                 # p. ej. ppo_s0, qlearning_a0.05_i5_s1
        # el prefijo más largo que encaje (dqn_mlp_s0 es de dqn_mlp, no de dqn); salta los CSV de este script
        prefijo = max((m for m in METODOS if nombre.startswith(m)), key=len, default=None)
        if prefijo is None:
            continue
        df = pd.read_csv(ruta)
        df.insert(0, "metodo", METODOS[prefijo])
        df.insert(1, "agente", nombre)
        df.insert(2, "semilla_agente", nombre.rsplit("_s", 1)[1] if "_s" in nombre else "-")
        tablas.append(df)
    return pd.concat(tablas, ignore_index=True)


def tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Por método: cada semilla da su tasa de éxito en los 50 circuitos; se resume con media ± desviación."""
    por_agente = df.groupby(["metodo", "agente"]).agg(
        exito=("llega_meta", "mean"), pct_vuelta=("pct_vuelta", "mean"), retorno=("retorno", "mean"))
    filas = []
    for metodo in (m for m in METODOS.values() if (df.metodo == m).any()):
        a = por_agente.loc[metodo]
        d = df[df.metodo == metodo]
        ok = d[d.llega_meta]
        filas.append({
            "metodo": metodo,
            "agentes": len(a),
            "vueltas": len(d),
            "exito_media_%": round(100 * a.exito.mean(), 1),
            "exito_std_%": round(100 * a.exito.std(ddof=0), 1) if len(a) > 1 else None,   # entre semillas
            "pct_vuelta_media": round(a.pct_vuelta.mean(), 1),
            "retorno_medio": round(a.retorno.mean(), 1),
            "tiempo_vuelta_s (solo completadas)": round(ok.tiempo_s.mean(), 1) if len(ok) else None,
            "fallos": d[~d.llega_meta].motivo_fin.value_counts().to_dict(),
        })
    return pd.DataFrame(filas)


def main() -> None:
    for version in ("final", "best"):
        if not glob.glob(os.path.join(CARPETA, version, "csv", "*.csv")):
            continue
        df = cargar(version)
        df.to_csv(os.path.join(CARPETA, version, "csv", "circuitos_todos.csv"), index=False)
        t = tabla(df)
        t.to_csv(os.path.join(CARPETA, version, "tabla_generalizacion.csv"), index=False)
        print(f"\n=== {version} ===\n{t.to_string(index=False)}")
    print(f"\nGuardado en {CARPETA}/final y best: tabla_generalizacion.csv y csv/circuitos_todos.csv")


if __name__ == "__main__":
    main()
