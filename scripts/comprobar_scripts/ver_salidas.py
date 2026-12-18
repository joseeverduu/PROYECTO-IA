"""Ver dónde y cómo empieza el coche según la semilla del reset (variación de la salida).

Dibuja la pista alrededor de la casilla de inicio vista desde arriba y, encima, la posición y la
dirección del coche al empezar con varias semillas:
    * la salida centrada (options={"centrado": True}), en negro;
    * las 10 salidas del test en línea / validación (20000-20009), en azul;
    * las primeras salidas del test final (10000-...), en naranja.
Guarda la figura en results/figuras/anexo/salidas.png y escribe una tabla con el lateral y el giro de cada salida.

Uso:  python scripts/comprobar_scripts/ver_salidas.py                  (figura + tabla)
      python scripts/comprobar_scripts/ver_salidas.py --ver            (además, abre la ventana del juego con cada salida)
      python scripts/comprobar_scripts/ver_salidas.py --test 100       (dibuja las 100 salidas del test)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402

CASILLAS_ANTES, CASILLAS_DESPUES = 4, 6          # trozo de pista que se dibuja alrededor del inicio


def salida(env, semilla=None, centrado=False):
    """Resetea y devuelve (x, y, dirección del morro, lateral, error de rumbo)."""
    obs, info = env.reset(seed=semilla, options={"centrado": centrado})
    coche = env.unwrapped.car.hull
    x, y = coche.position
    morro = np.array(coche.GetWorldVector((0, 1)))
    return x, y, morro, obs[0], obs[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ver las posiciones de salida del coche.")
    parser.add_argument("--tramo", default="configs/tramo.yaml")
    parser.add_argument("--validacion", type=int, default=10, help="nº de semillas de validación (desde 20000)")
    parser.add_argument("--test", type=int, default=10, help="nº de semillas de test (desde la del YAML)")
    parser.add_argument("--ver", action="store_true", help="abrir la ventana del juego con cada salida")
    args = parser.parse_args()
    if not args.ver:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = cargar_config(args.tramo)
    env = crear_entorno(config, observacion="caracteristicas")
    base = env.unwrapped
    inicio = config["circuito"]["inicio"]
    grupos = [
        ("validación (test en línea)", "tab:blue", range(20000, 20000 + args.validacion)),
        ("test final", "tab:orange",
         range(config["evaluacion"]["semilla_inicial"], config["evaluacion"]["semilla_inicial"] + args.test)),
    ]

    # ---------------------------------------------------------------- tabla
    centro = salida(env, centrado=True)
    print(f"{'semilla':>8} {'lateral (semianchos)':>21} {'giro (grados)':>14}")
    print(f"{'centrada':>8} {centro[3]:>21.3f} {0:>14.2f}")
    puntos = []
    for nombre, color, semillas in grupos:
        for s in semillas:
            x, y, morro, lateral, rumbo = salida(env, semilla=s)
            giro = np.degrees(rumbo - centro[4])            # respecto a la salida centrada
            puntos.append((x, y, morro, color))
            if len(semillas) <= 20:
                print(f"{s:>8} {lateral:>+21.3f} {giro:>+14.2f}")

    # ---------------------------------------------------------------- figura
    fig, ax = plt.subplots(figsize=(7, 7))
    for i in range(inicio - CASILLAS_ANTES, inicio + CASILLAS_DESPUES):
        vertices = np.array(base.road[i].fixtures[0].shape.vertices)
        ax.fill(vertices[:, 0], vertices[:, 1], color="#b5b5b5", ec="white", lw=0.5, zorder=0)
    largo = 4.0
    for x, y, morro, color in puntos:
        ax.arrow(x, y, *(morro * largo), color=color, width=0.04, head_width=0.3, alpha=0.8, zorder=2)
    x, y, morro = centro[:3]
    ax.arrow(x, y, *(morro * largo), color="black", width=0.06, head_width=0.35, zorder=3)
    for nombre, color, semillas in grupos:
        ax.plot([], [], color=color, lw=3, label=f"{nombre}: semillas {semillas.start}-{semillas.stop - 1}")
    ax.plot([], [], color="black", lw=3, label="salida centrada")
    ax.set_aspect("equal")
    ax.set_title("Salidas del coche: posición (base de la flecha) y dirección del morro")
    ax.legend(loc="best", fontsize=8)
    # encuadre: alrededor de la salida
    ax.set_xlim(centro[0] - 9, centro[0] + 5)
    ax.set_ylim(centro[1] - 7, centro[1] + 7)
    fig.tight_layout()
    Path("results/figuras/anexo").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figuras/anexo/salidas.png", dpi=130)
    print("\nFigura guardada en results/figuras/anexo/salidas.png")
    env.close()

    # ---------------------------------------------------------------- ventana del juego
    if args.ver:
        plt.show(block=False)
        env = crear_entorno(config, observacion="caracteristicas", render_mode="human")
        for nombre, color, semillas in grupos:
            for s in list(semillas)[:5]:
                print(f"Mostrando salida con semilla {s} ({nombre})")
                env.reset(seed=s)
                for _ in range(40):                          # ~3 s quieto (acción 0 = nada)
                    env.step(0)
        env.close()


if __name__ == "__main__":
    main()
