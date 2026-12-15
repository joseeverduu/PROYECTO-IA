"""Resumen del experimento de generalización (lee los CSV que deja scripts/generalizacion.py).

Guarda en results/generalizacion/:
    circuitos_todos.csv          una fila por (agente, circuito): los 7 agentes juntos
    mapa_generalizacion.png      mapa de calor: % de vuelta de cada agente (filas) en cada circuito (columnas)
    tabla_generalizacion.csv     por método: tasa de éxito (media ± desviación entre sus 3 semillas),
                                 % de vuelta, retorno y tiempo de vuelta

Uso:  python scripts/generalizacion_resumen.py
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

CARPETA = "results/generalizacion"
METODOS = {"heuristico": "Heurístico", "qlearning": "Q-learning", "ppo": "PPO"}
PRIMER = 5000                   # semilla del primer circuito (el 0 de la figura)


def cargar() -> pd.DataFrame:
    tablas = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA, "*.csv"))):
        nombre = os.path.basename(ruta)[:-4]                 # p. ej. ppo_s0, qlearning_a0.05_i5_s1
        prefijo = nombre.split("_")[0]
        if prefijo not in METODOS:                           # salta los CSV que genera este script
            continue
        df = pd.read_csv(ruta)
        df.insert(0, "metodo", METODOS[prefijo])
        df.insert(1, "agente", nombre)
        df.insert(2, "semilla_agente", nombre.rsplit("_s", 1)[1] if "_s" in nombre else "-")
        tablas.append(df)
    return pd.concat(tablas, ignore_index=True)


def figura(df: pd.DataFrame) -> None:
    """Mapa de calor: una fila por agente, una columna por circuito; el color es el % de la vuelta
    recorrido (claro = poco, oscuro = toda) y un punto blanco marca las vueltas completadas."""
    agentes = [a for m in METODOS.values() for a in sorted(df.loc[df.metodo == m, "agente"].unique())]
    pct = df.pivot(index="agente", columns="circuito", values="pct_vuelta").loc[agentes]
    meta = df.pivot(index="agente", columns="circuito", values="llega_meta").loc[agentes].astype(bool)
    etiquetas = []
    for a in agentes:
        d = df[df.agente == a]
        nombre = d.metodo.iloc[0] + ("" if d.metodo.iloc[0] == "Heurístico" else f" s{d.semilla_agente.iloc[0]}")
        etiquetas.append(f"{nombre}  ({100 * d.llega_meta.mean():.0f} % completadas)")

    rampa = LinearSegmentedColormap.from_list("azul", ["#eef5fe", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(14, 4.2))
    im = ax.imshow(pct.values, cmap=rampa, vmin=0, vmax=100, aspect="auto")
    filas, columnas = np.nonzero(meta.values)
    ax.scatter(columnas, filas, s=12, color="white", edgecolors="#0e3d7e", linewidths=0.6,
               label="vuelta completada")
    # separación blanca entre celdas y una línea más gruesa entre métodos
    ax.set_xticks(np.arange(-0.5, pct.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, pct.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    agentes_por_metodo = [df.loc[df.metodo == m, "agente"].nunique() for m in METODOS.values()]
    for limite in np.cumsum(agentes_por_metodo)[:-1]:
        ax.axhline(limite - 0.5, color="white", linewidth=5)
    ax.set_yticks(range(len(agentes)), etiquetas)
    ax.set_xticks(range(0, pct.shape[1], 5), [str(c - PRIMER) for c in pct.columns[::5]])
    ax.set_xlabel("circuito nuevo (0-49; semillas de CarRacing 5000-5049)")
    ax.set_title("Generalización: % de la vuelta recorrido en 50 circuitos que nunca han visto")
    barra = fig.colorbar(im, ax=ax, pad=0.01)
    barra.set_label("% de la vuelta")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, "mapa_generalizacion.png"), dpi=150)
    plt.close(fig)


def tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Por método: cada semilla da su tasa de éxito en los 50 circuitos; se resume con media ± desviación."""
    por_agente = df.groupby(["metodo", "agente"]).agg(
        exito=("llega_meta", "mean"), pct_vuelta=("pct_vuelta", "mean"), retorno=("retorno", "mean"))
    filas = []
    for metodo in METODOS.values():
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
    df = cargar()
    df.to_csv(os.path.join(CARPETA, "circuitos_todos.csv"), index=False)
    figura(df)
    t = tabla(df)
    t.to_csv(os.path.join(CARPETA, "tabla_generalizacion.csv"), index=False)
    print(t.to_string(index=False))
    print(f"\nGuardado en {CARPETA}/: circuitos_todos.csv, mapa_generalizacion.png, tabla_generalizacion.csv")


if __name__ == "__main__":
    main()
