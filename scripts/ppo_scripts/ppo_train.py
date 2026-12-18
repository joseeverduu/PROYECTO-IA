"""Entrena PPO en el tramo y guarda todo en una carpeta de resultados (igual que dqn_train.py).

Guarda en <resultados del YAML>/<nombre>/ (p. ej. results/metodos/ppo/s0):
    modelo.pt       pesos de la red (política + valor)
    config.yaml     la configuración exacta usada
    historial.csv   una fila por episodio terminado (de cualquiera de los entornos) y el test en línea
    curvas.png      curvas de aprendizaje (en pasos)
    coste.json      minutos, pasos, episodios y hardware

Uso:  python scripts/ppo_scripts/ppo_train.py --config configs/ppo.yaml
      python scripts/ppo_scripts/ppo_train.py --config configs/ppo.yaml --seed 1 --pasos 1000000 --nombre pilotos/piloto_s1
Después:  python scripts/ppo_scripts/ppo_test.py --carpeta results/metodos/ppo/s0
"""
import argparse
import copy
import functools
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.ppo import PPO  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402


def entrenar(config: dict, config_tramo: dict, carpeta: str, mostrar: bool = False,
             barra: bool = True) -> pd.DataFrame:
    os.makedirs(carpeta, exist_ok=True)
    torch.set_num_threads(config.get("hilos_cpu", 1))
    fabrica = functools.partial(crear_entorno, config_tramo, config["observacion"])   # una por proceso
    env = fabrica()
    agente = PPO(env, config, seed=config["semilla"], crear_entorno=fabrica)

    t0 = time.perf_counter()
    historial = pd.DataFrame(agente.train(config["pasos"], barra=barra))
    minutos = (time.perf_counter() - t0) / 60

    agente.save_model(os.path.join(carpeta, "modelo.pt"))
    with open(os.path.join(carpeta, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"ppo": config, "tramo": config_tramo}, f, allow_unicode=True, sort_keys=False)
    historial.to_csv(os.path.join(carpeta, "historial.csv"), index=False)
    gpu = torch.cuda.get_device_name(0) if agente.dispositivo.type == "cuda" else None
    pasos = int(historial["paso"].max())
    with open(os.path.join(carpeta, "coste.json"), "w", encoding="utf-8") as f:
        json.dump({"minutos": round(minutos, 2), "pasos": pasos, "episodios": len(historial),
                   "dispositivo": agente.dispositivo.type, "gpu": gpu,
                   "entornos_en_paralelo": config["hiperparametros"]["n_entornos"]}, f, indent=2)
    env.close()

    ultimos = historial.tail(100)
    print(f"\nEntrenamiento: {len(historial)} episodios, ~{pasos} pasos, {minutos:.1f} min "
          f"({agente.dispositivo.type}{', ' + gpu if gpu else ''})")
    print(f"Últimos 100 episodios de entrenamiento: retorno {ultimos['retorno'].mean():.1f}, "
          f"meta {ultimos['llega_meta'].mean():.0%}")
    print(f"Guardado en {carpeta}/")
    dibujar_curvas(historial, os.path.join(carpeta, "curvas.png"), mostrar)
    return historial


def dibujar_curvas(historial: pd.DataFrame, ruta: str, mostrar: bool) -> None:
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ventana = 50
    x = historial["paso"]
    test = historial.dropna(subset=["test_retorno"])
    fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    axs[0].plot(x, historial["retorno"], color="tab:blue", alpha=0.15, lw=0.8)
    axs[0].plot(x, historial["retorno"].rolling(ventana, min_periods=1).mean(), color="tab:blue", lw=2,
                label=f"entrenamiento (media de {ventana} episodios)")
    axs[0].plot(test["paso"], test["test_retorno"], "o-", color="tab:orange", ms=3, label="test en línea (voraz)")
    for nombre, color in (("heuristico", "tab:green"), ("aleatorio", "tab:red")):
        ruta_base = os.path.join("results", "baselines", f"{nombre}_resumen.json")
        if os.path.exists(ruta_base):
            with open(ruta_base, encoding="utf-8") as f:
                axs[0].axhline(json.load(f)["retorno_media"], color=color, ls="--", lw=1, label=nombre)
    axs[0].set_ylabel("retorno del episodio")
    axs[0].legend(fontsize=8)
    axs[1].plot(x, historial["llega_meta"].astype(float).rolling(ventana, min_periods=1).mean(),
                color="tab:blue", lw=2, label="entrenamiento")
    axs[1].plot(test["paso"], test["test_exito"], "o-", color="tab:orange", ms=3, label="test en línea")
    axs[1].set_ylabel("tasa de llegada a meta")
    axs[1].set_ylim(-0.05, 1.05)
    axs[1].legend(fontsize=8)
    ent = historial.dropna(subset=["entropia"])
    axs[2].plot(ent["paso"], ent["entropia"], color="tab:purple", lw=1)
    axs[2].set_ylabel("entropía de la política\n(ln 5 = 1,61: al azar)")
    axs[2].set_xlabel("paso de entrenamiento (suma de los entornos)")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle("PPO: curvas de aprendizaje")
    plt.tight_layout()
    fig.savefig(ruta, dpi=110)
    if mostrar:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenar PPO.")
    parser.add_argument("--config", default="configs/ppo.yaml")
    parser.add_argument("--tramo", default="configs/tramo.yaml")
    parser.add_argument("--seed", type=int, default=None, help="sustituye a la semilla del YAML")
    parser.add_argument("--pasos", type=int, default=None, help="sustituye al presupuesto de pasos del YAML")
    parser.add_argument("--nombre", default=None, help="subcarpeta de resultados (por defecto s<semilla>)")
    parser.add_argument("--mostrar", action="store_true", help="enseñar la figura al acabar")
    args = parser.parse_args()

    config = copy.deepcopy(cargar_config(args.config))
    if args.seed is not None:
        config["semilla"] = args.seed
    if args.pasos is not None:
        config["pasos"] = args.pasos
    nombre = args.nombre or f"s{config['semilla']}"
    entrenar(config, cargar_config(args.tramo), str(Path(config["resultados"]) / nombre), args.mostrar)


if __name__ == "__main__":
    main()
