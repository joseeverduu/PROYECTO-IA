"""Dibuja circuitos de CarRacing-v3 para elegir el tramo (semilla, casilla de inicio K y de meta M).

Modos de uso (con el entorno virtual activado, desde la carpeta del repositorio):

  1) Galería: 12 circuitos de un vistazo
        python scripts/comprobar_scripts/ver_circuitos.py                 (semillas 0 a 11)
        python scripts/comprobar_scripts/ver_circuitos.py --desde 12      (semillas 12 a 23)

  2) Detalle de un circuito: curvas coloreadas y numeradas, casillas numeradas cada 10
        python scripts/comprobar_scripts/ver_circuitos.py --seed 7

  3) Detalle con el tramo marcado (K = inicio, M = meta)
        python scripts/comprobar_scripts/ver_circuitos.py --seed 7 --inicio 120 --meta 210

Colores: gris = recta · azul = curva a la izquierda · rojo = curva a la derecha.
El coche avanza en el sentido de las casillas crecientes (0, 1, 2, ...).
En el modo detalle, la terminal lista cada curva con sus casillas y su ángulo de giro.
Añade --guardar para guardar la figura como PNG en la carpeta results/figuras/anexo/.
"""
import argparse
import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

UMBRAL_CURVA = 0.02   # rad de giro por casilla a partir del cual una casilla se considera curva
HUECO_MAX = 3         # casillas rectas como máximo dentro de una misma curva
ANGULO_MIN = 20.0     # grados de giro mínimos para contar una curva


def cargar_circuito(seed: int) -> np.ndarray:
    """Devuelve las posiciones (x, y) del centro de cada casilla del circuito de esa semilla."""
    env = gym.make("CarRacing-v3", continuous=False)
    env.reset(seed=seed)
    puntos = np.array([casilla[2:4] for casilla in env.unwrapped.track])
    env.close()
    return puntos


def giro_por_casilla(puntos: np.ndarray) -> np.ndarray:
    """Cambio de dirección (rad) entre cada casilla y la siguiente. Positivo = izquierda."""
    tramos = np.diff(np.vstack([puntos, puntos[:1]]), axis=0)      # circuito cerrado
    rumbo = np.arctan2(tramos[:, 1], tramos[:, 0])
    giro = np.roll(rumbo, -1) - rumbo
    return np.angle(np.exp(1j * giro))                              # lleva el giro a (-pi, pi]


def detectar_curvas(giro: np.ndarray) -> list[dict]:
    """Agrupa casillas con giro en curvas: inicio, fin, ángulo total (grados) y sentido."""
    curvas, actual, sentido = [], None, 0
    for i, g in enumerate(giro):
        s = int(np.sign(g)) if abs(g) > UMBRAL_CURVA else 0
        if s != 0 and actual is not None and s == sentido and i - actual["fin"] <= HUECO_MAX + 1:
            actual["fin"] = i
        elif s != 0:
            if actual is not None:
                curvas.append(actual)
            actual, sentido = {"inicio": i, "fin": i}, s
    if actual is not None:
        curvas.append(actual)
    resultado = []
    for c in curvas:
        angulo = float(np.degrees(giro[c["inicio"]:c["fin"] + 1].sum()))
        if abs(angulo) >= ANGULO_MIN:
            c["angulo"] = angulo
            c["sentido"] = "izquierda" if angulo > 0 else "derecha"
            resultado.append(c)
    return resultado


def dibujar(ax, puntos, giro, titulo, detalle=False, curvas=None, inicio=None, meta=None):
    colores = np.where(giro > UMBRAL_CURVA, "tab:blue", np.where(giro < -UMBRAL_CURVA, "tab:red", "gray"))
    n = len(puntos)
    for i in range(n):
        j = (i + 1) % n
        ax.plot(puntos[[i, j], 0], puntos[[i, j], 1], color=colores[i], lw=4 if detalle else 3,
                solid_capstyle="round", alpha=0.35 if (inicio is not None and not _en_tramo(i, inicio, meta, n)) else 1)
    # salida y sentido de la marcha
    ax.plot(*puntos[0], "o", color="green", ms=9, zorder=5)
    ax.annotate("", xy=puntos[6], xytext=puntos[0],
                arrowprops=dict(arrowstyle="->", color="green", lw=2), zorder=5)
    if detalle:
        centro = puntos.mean(axis=0)
        for i in range(0, n, 10):
            hacia_fuera = puntos[i] - centro
            hacia_fuera = hacia_fuera / (np.linalg.norm(hacia_fuera) + 1e-9)
            ax.annotate(str(i), puntos[i] + 9 * hacia_fuera, fontsize=7, color="dimgray",
                        ha="center", va="center")
            ax.plot(*puntos[i], ".", color="black", ms=3)
        for k, c in enumerate(curvas or [], start=1):
            medio = puntos[(c["inicio"] + c["fin"]) // 2]
            ax.annotate(f"C{k}", medio, fontsize=10, fontweight="bold", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=0.8), zorder=6)
        if inicio is not None:
            ax.plot(*puntos[inicio], "s", color="orange", ms=11, zorder=7, label=f"inicio K={inicio}")
            ax.plot(*puntos[meta], "*", color="purple", ms=16, zorder=7, label=f"meta M={meta}")
            ax.legend(loc="lower left", fontsize=20, markerscale=1.4)
    ax.set_title(titulo)
    ax.set_aspect("equal")
    ax.axis("off")


def _en_tramo(i, inicio, meta, n):
    return (i - inicio) % n <= (meta - inicio) % n


def galeria(desde: int, guardar: bool):
    fig, axs = plt.subplots(3, 4, figsize=(16, 12))
    for k, ax in enumerate(axs.flat):
        seed = desde + k
        puntos = cargar_circuito(seed)
        giro = giro_por_casilla(puntos)
        n_curvas = len(detectar_curvas(giro))
        dibujar(ax, puntos, giro, f"semilla {seed} · {len(puntos)} casillas · {n_curvas} curvas")
    fig.suptitle("Circuitos de CarRacing-v3 (verde = salida y sentido · azul = izquierda · rojo = derecha)")
    plt.tight_layout()
    _mostrar(fig, guardar, f"galeria_{desde}_{desde + 11}.png")


def detalle(seed: int, inicio, meta, guardar: bool):
    puntos = cargar_circuito(seed)
    n = len(puntos)
    giro = giro_por_casilla(puntos)
    curvas = detectar_curvas(giro)

    print(f"\nCircuito de la semilla {seed}: {n} casillas, {len(curvas)} curvas")
    print(f"{'curva':>5} | {'casillas':>11} | {'longitud':>9} | {'giro':>11} | sentido")
    for k, c in enumerate(curvas, start=1):
        print(f"{'C' + str(k):>5} | {c['inicio']:4d} -> {c['fin']:4d} | {c['fin'] - c['inicio'] + 1:5d} cas | "
              f"{abs(c['angulo']):5.0f} grados | {c['sentido']}")

    titulo = f"Semilla {seed} · {n} casillas"
    if inicio is not None:
        if meta is None:
            raise SystemExit("Si indicas --inicio, indica también --meta.")
        longitud = (meta - inicio) % n + 1
        dentro = [k for k, c in enumerate(curvas, start=1)
                  if _en_tramo(c["inicio"], inicio, meta, n) and _en_tramo(c["fin"], inicio, meta, n)]
        print(f"\nTramo K={inicio} -> M={meta}: {longitud} casillas, curvas completas dentro: "
              f"{', '.join('C' + str(k) for k in dentro) or 'ninguna'} ({len(dentro)})")
        titulo += f" · tramo {inicio}→{meta}: {longitud} casillas, {len(dentro)} curvas"

    fig, ax = plt.subplots(figsize=(11, 11))
    dibujar(ax, puntos, giro, titulo, detalle=True, curvas=curvas, inicio=inicio, meta=meta)
    plt.tight_layout()
    nombre = f"semilla_{seed}" + (f"_{inicio}_{meta}" if inicio is not None else "") + ".png"
    _mostrar(fig, guardar, nombre)


def _mostrar(fig, guardar, nombre):
    if guardar:
        carpeta = os.path.join("results", "figuras", "anexo")
        os.makedirs(carpeta, exist_ok=True)
        ruta = os.path.join(carpeta, nombre)
        fig.savefig(ruta, dpi=110)
        print(f"Figura guardada en {ruta}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Ver circuitos de CarRacing-v3 para elegir el tramo.")
    parser.add_argument("--desde", type=int, default=0, help="primera semilla de la galería")
    parser.add_argument("--seed", type=int, default=None, help="ver un circuito en detalle")
    parser.add_argument("--inicio", type=int, default=None, help="casilla de inicio K del tramo")
    parser.add_argument("--meta", type=int, default=None, help="casilla de meta M del tramo")
    parser.add_argument("--guardar", action="store_true", help="guardar la figura en results/figuras/anexo/")
    args = parser.parse_args()

    if args.seed is None:
        galeria(args.desde, args.guardar)
    else:
        detalle(args.seed, args.inicio, args.meta, args.guardar)


if __name__ == "__main__":
    main()

# python scripts\comprobar_scripts\ver_circuitos.py --seed 1002 --inicio 105 --meta 207

