"""¿La variación de la salida llega a las curvas o se borra en los primeros metros?

Hace conducir a uno o varios agentes desde las salidas de VALIDACIÓN y, en cada casilla del tramo,
mide cuánto se diferencian los recorridos entre sí (desviación entre episodios) en:
    * posición lateral al pasar por la casilla,
    * velocidad al pasar por la casilla,
    * momento en que pasa por la casilla (segundos desde la salida).
Debajo dibuja el giro de la pista en cada casilla, para ver dónde están las curvas.
Si las desviaciones siguen siendo > 0 en las curvas, cada salida da una entrada distinta en ellas.

Guarda la figura en results/figuras/anexo/dispersion_salida.png.

Uso:  python scripts/comprobar_scripts/ver_dispersion.py                                   (solo el heurístico)
      python scripts/comprobar_scripts/ver_dispersion.py --qlearning results/metodos/qlearning/pilotos/s0_20k   (+ un Q-learning entrenado)
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.heuristico import ControladorHeuristico  # noqa: E402
from src.agents.qlearning_discreto import QLearningD  # noqa: E402
from src.envs.tramo_wrapper import FPS, cargar_config, crear_entorno  # noqa: E402

SEMILLA_VALIDACION = 20000


def recorrer(env, politica, semilla: int, inicio: int, meta: int) -> tuple[dict, bool]:
    """Un episodio. Devuelve {casilla: (lateral, velocidad, segundos)} la primera vez que pasa por
    cada casilla del tramo, y si llegó a meta."""
    obs, _ = env.reset(seed=semilla)
    paso = {}
    while True:
        casilla = env.idx_cercana                   # casilla más cercana al coche (la calcula el wrapper)
        if inicio <= casilla <= meta and casilla not in paso:
            paso[casilla] = (obs[0], obs[2], env.frames / FPS)
        obs, _, terminated, truncated, info = env.step(politica(obs))
        if terminated or truncated:
            return paso, info["llega_meta"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispersión de los recorridos según la salida.")
    parser.add_argument("--tramo", default="configs/tramo.yaml")
    parser.add_argument("--qlearning", nargs="*", default=[], help="carpetas de Q-learning entrenados")
    parser.add_argument("--episodios", type=int, default=100)
    args = parser.parse_args()

    config = cargar_config(args.tramo)
    env = crear_entorno(config, observacion="caracteristicas")
    inicio, meta = config["circuito"]["inicio"], config["circuito"]["meta"]

    politicas = {"heurístico": ControladorHeuristico().elegir_accion}
    for carpeta in args.qlearning:
        cq = cargar_config(os.path.join(carpeta, "config.yaml"))["qlearning"]
        agente = QLearningD(env, cq, seed=cq["semilla"])
        agente.read_model(os.path.join(carpeta, "modelo.npz"))
        politicas[f"Q-learning ({Path(carpeta).name})"] = agente.politica_voraz

    casillas = np.arange(inicio, meta + 1)
    fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True,
                            gridspec_kw={"height_ratios": [1, 1, 1, 0.7]})
    print(f"{args.episodios} salidas de validación (semillas {SEMILLA_VALIDACION}-"
          f"{SEMILLA_VALIDACION + args.episodios - 1})\n")
    for nombre, politica in politicas.items():
        datos = [recorrer(env, politica, SEMILLA_VALIDACION + k, inicio, meta) for k in range(args.episodios)]
        exito = np.mean([llega for _, llega in datos])
        desv = np.full((len(casillas), 3), np.nan)
        for i, c in enumerate(casillas):
            valores = np.array([paso[c] for paso, _ in datos if c in paso])
            if len(valores) >= 10:                  # con pocos episodios la desviación no es fiable
                desv[i] = valores.std(axis=0)
        for ax, j in zip(axs[:3], range(3)):
            ax.plot(casillas, desv[:, j], lw=2, label=nombre)
        print(f"{nombre}: llega a meta {exito:.0%} | desv. lateral: salida {desv[0, 0]:.2f}, "
              f"en el tramo {np.nanmin(desv[5:, 0]):.2f}-{np.nanmax(desv[5:, 0]):.2f} semianchos | "
              f"desv. del tiempo al final {desv[~np.isnan(desv[:, 2]), 2][-1]:.2f} s")

    env.reset(seed=0, options={"centrado": True})
    axs[3].bar(casillas, np.degrees(env.giros[casillas]), color="#888888", width=0.8)
    titulos = ["desv. de la posición lateral\n(semianchos de pista)", "desv. de la velocidad",
               "desv. del momento de paso (s)", "giro de la pista\npor casilla (grados)"]
    for ax, titulo in zip(axs, titulos):
        ax.set_ylabel(titulo, fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=9)
    axs[3].set_xlabel("casilla del tramo")
    fig.suptitle(f"Diferencias entre recorridos desde {args.episodios} salidas distintas (semillas de validación)")
    fig.tight_layout()
    Path("results/figuras/anexo").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figuras/anexo/dispersion_salida.png", dpi=120)
    print("\nFigura guardada en results/figuras/anexo/dispersion_salida.png")
    env.close()


if __name__ == "__main__":
    main()
