"""Entrena Q-learning discretizado en el tramo y guarda todo en una carpeta de resultados.

Guarda en results/metodos/qlearning/<nombre>/:
    modelo.npz      tabla Q (y visitas por estado)
    config.yaml     la configuración exacta usada (para poder testear y reproducir)
    historial.csv   una fila por episodio: retorno, epsilon, meta, ... y el test en línea
    curvas.png      curvas de aprendizaje
    coste.json      minutos, pasos y estados visitados
    (con --mejor)   intermedios/ con el modelo de cada test en línea, modelo_mejor y mejor.json

Uso:  python scripts/qlearning_scripts/qlearning_train.py                      (configs/qlearning.yaml, semilla del YAML)
      python scripts/qlearning_scripts/qlearning_train.py --seed 1 --mostrar   (otra semilla y enseñar la figura)
Después:  python scripts/qlearning_scripts/qlearning_test.py --carpeta results/metodos/qlearning/s0
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.qlearning_discreto import QLearningD  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import guardar_mejor  # noqa: E402


def entrenar(config_q: dict, config_tramo: dict, carpeta: str, mostrar: bool = False,
             barra: bool = True, mejor: bool = False) -> pd.DataFrame:
    """Entrena con config_q y guarda modelo, configuración, historial y curvas en 'carpeta'."""
    os.makedirs(carpeta, exist_ok=True)
    env = crear_entorno(config_tramo, observacion="caracteristicas")
    agente = QLearningD(env, config_q, seed=config_q["semilla"])

    intermedios = os.path.join(carpeta, "intermedios") if mejor else None
    if mejor:
        os.makedirs(intermedios, exist_ok=True)

    t0 = time.perf_counter()
    historial = pd.DataFrame(agente.train(config_q["episodios"], barra=barra, intermedios=intermedios))
    minutos = (time.perf_counter() - t0) / 60

    agente.save_model(os.path.join(carpeta, "modelo.npz"))
    with open(os.path.join(carpeta, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"qlearning": config_q, "tramo": config_tramo}, f, allow_unicode=True, sort_keys=False)
    historial.to_csv(os.path.join(carpeta, "historial.csv"), index=False)
    if mejor:
        guardar_mejor(historial, carpeta, ".npz")
    visitados, total = agente.estados_visitados()
    with open(os.path.join(carpeta, "coste.json"), "w", encoding="utf-8") as f:   # coste (métrica de la guía)
        json.dump({"minutos": round(minutos, 2), "pasos": int(historial["pasos"].sum()),
                   "episodios": len(historial), "estados_visitados": visitados, "estados_totales": total}, f, indent=2)

    ultimos = historial.tail(100)
    print(f"\nEntrenamiento: {len(historial)} episodios, {historial['pasos'].sum()} pasos, {minutos:.1f} min")
    print(f"Estados visitados: {visitados} de {total} ({visitados / total:.0%})")
    print(f"Últimos 100 episodios de entrenamiento: retorno {ultimos['retorno'].mean():.1f}, "
          f"meta {ultimos['llega_meta'].mean():.0%}")
    print(f"Guardado en {carpeta}/")
    dibujar_curvas(historial, os.path.join(carpeta, "curvas.png"), mostrar)
    return historial


def dibujar_curvas(historial: pd.DataFrame, ruta: str, mostrar: bool) -> None:
    if not mostrar:
        matplotlib.use("Agg")                 # sin ventana: solo guardar el PNG
    import matplotlib.pyplot as plt

    ventana = 100
    ep = historial["episodio"]
    test = historial.dropna(subset=["test_retorno"])
    fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axs[0].plot(ep, historial["retorno"], color="tab:blue", alpha=0.15, lw=0.8)
    axs[0].plot(ep, historial["retorno"].rolling(ventana, min_periods=1).mean(), color="tab:blue",
                lw=2, label=f"entrenamiento (media de {ventana} episodios)")
    axs[0].plot(test["episodio"], test["test_retorno"], "o-", color="tab:orange", ms=4,
                label="test en línea (voraz)")
    for nombre, color in (("heuristico", "tab:green"), ("aleatorio", "tab:red")):
        ruta_base = os.path.join("results", "baselines", f"{nombre}_resumen.json")
        if os.path.exists(ruta_base):
            with open(ruta_base, encoding="utf-8") as f:
                axs[0].axhline(json.load(f)["retorno_media"], color=color, ls="--", lw=1, label=nombre)
    axs[0].set_ylabel("retorno del episodio")
    axs[0].legend(fontsize=8)

    axs[1].plot(ep, historial["llega_meta"].astype(float).rolling(ventana, min_periods=1).mean(),
                color="tab:blue", lw=2, label="entrenamiento")
    axs[1].plot(test["episodio"], test["test_exito"], "o-", color="tab:orange", ms=4, label="test en línea")
    axs[1].set_ylabel("tasa de llegada a meta")
    axs[1].set_ylim(-0.05, 1.05)
    axs[1].legend(fontsize=8)

    axs[2].plot(ep, historial["epsilon"], color="tab:purple", lw=2)
    axs[2].set_ylabel("epsilon")
    axs[2].set_xlabel("episodio de entrenamiento")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle("Q-learning discretizado: curvas de aprendizaje")
    plt.tight_layout()
    fig.savefig(ruta, dpi=110)
    if mostrar:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenar Q-learning discretizado.")
    parser.add_argument("--config", default="configs/qlearning.yaml")
    parser.add_argument("--tramo", default="configs/tramo.yaml")
    parser.add_argument("--seed", type=int, default=None, help="sustituye a la semilla del YAML")
    parser.add_argument("--episodios", type=int, default=None, help="sustituye a los episodios del YAML")
    parser.add_argument("--alpha", type=float, default=None, help="sustituye a alpha del YAML")
    parser.add_argument("--intervalos", type=int, default=None, help="sustituye a los intervalos por característica")
    parser.add_argument("--epsilon-porcentaje", type=float, default=None,
                        help="fracción de los episodios en la que epsilon llega al mínimo (sustituye al YAML)")
    parser.add_argument("--mejor", action="store_true",
                        help="guardar además el mejor modelo del entrenamiento (modelo_mejor), no solo el final")
    parser.add_argument("--nombre", default=None, help="carpeta dentro de results/metodos/qlearning (por defecto s<semilla>)")
    parser.add_argument("--mostrar", action="store_true", help="enseñar la figura al acabar")
    args = parser.parse_args()

    config_q = copy.deepcopy(cargar_config(args.config))
    if args.seed is not None:
        config_q["semilla"] = args.seed
    if args.episodios is not None:
        config_q["episodios"] = args.episodios
    if args.alpha is not None:
        config_q["hiperparametros"]["alpha"] = args.alpha
    if args.intervalos is not None:
        config_q["discretizacion"]["intervalos"] = args.intervalos
    if args.epsilon_porcentaje is not None:
        config_q["hiperparametros"]["epsilon_porcentaje"] = args.epsilon_porcentaje
    nombre = args.nombre or f"s{config_q['semilla']}"
    entrenar(config_q, cargar_config(args.tramo), os.path.join("results", "metodos", "qlearning", nombre), args.mostrar,
             mejor=args.mejor)


if __name__ == "__main__":
    main()
