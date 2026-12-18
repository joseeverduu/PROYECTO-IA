"""Entrena DQN-MLP, DQN o Double DQN en el tramo y guarda todo en una carpeta de resultados.

El mismo script sirve para los tres; lo que cambia es la configuración:
    configs/dqn_mlp.yaml            DQN-MLP (características, CPU)
    configs/dqn.yaml                DQN con imagen (GPU)
    cualquiera de los dos + --double   Double DQN

Guarda en <resultados del YAML>/<nombre>/ (p. ej. results/metodos/dqn_mlp/s0):
    modelo.pt       pesos de la red online
    config.yaml     la configuración exacta usada (para poder testear y reproducir)
    historial.csv   una fila por episodio (retorno, epsilon, pérdida...) y el test en línea
    curvas.png      curvas de aprendizaje (en pasos) y sobreestimación
    coste.json      minutos, pasos, episodios y hardware
    (con --mejor)   intermedios/ con el modelo de cada test en línea, modelo_mejor y mejor.json

Uso:  python scripts/dqn_scripts/dqn_train.py --config configs/dqn_mlp.yaml
      python scripts/dqn_scripts/dqn_train.py --config configs/dqn_mlp.yaml --seed 1 --pasos 300000 --nombre pilotos/piloto
      python scripts/dqn_scripts/dqn_train.py --config configs/dqn.yaml --double
Después:  python scripts/dqn_scripts/dqn_test.py --carpeta results/metodos/dqn_mlp/s0
"""
import argparse
import copy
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
from src.agents.dqn import DQN  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import guardar_mejor  # noqa: E402


def entrenar(config: dict, config_tramo: dict, carpeta: str, mostrar: bool = False,
             barra: bool = True, mejor: bool = False) -> pd.DataFrame:
    """Entrena con 'config' y guarda modelo, configuración, historial, coste y curvas en 'carpeta'."""
    os.makedirs(carpeta, exist_ok=True)
    torch.set_num_threads(config.get("hilos_cpu", 1))
    env = crear_entorno(config_tramo, observacion=config["observacion"])
    agente = DQN(env, config, seed=config["semilla"])

    intermedios = os.path.join(carpeta, "intermedios") if mejor else None
    if mejor:
        os.makedirs(intermedios, exist_ok=True)

    t0 = time.perf_counter()
    historial = pd.DataFrame(agente.train(config["pasos"], barra=barra, intermedios=intermedios))
    minutos = (time.perf_counter() - t0) / 60

    agente.save_model(os.path.join(carpeta, "modelo.pt"))
    with open(os.path.join(carpeta, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"dqn": config, "tramo": config_tramo}, f, allow_unicode=True, sort_keys=False)
    historial.to_csv(os.path.join(carpeta, "historial.csv"), index=False)
    if mejor:
        guardar_mejor(historial, carpeta, ".pt")
    gpu = torch.cuda.get_device_name(0) if agente.dispositivo.type == "cuda" else None
    with open(os.path.join(carpeta, "coste.json"), "w", encoding="utf-8") as f:
        json.dump({"minutos": round(minutos, 2), "pasos": int(historial["pasos"].sum()),
                   "episodios": len(historial), "dispositivo": agente.dispositivo.type, "gpu": gpu}, f, indent=2)
    env.close()

    ultimos = historial.tail(100)
    print(f"\nEntrenamiento: {len(historial)} episodios, {historial['pasos'].sum()} pasos, {minutos:.1f} min "
          f"({agente.dispositivo.type}{', ' + gpu if gpu else ''})")
    print(f"Últimos 100 episodios de entrenamiento: retorno {ultimos['retorno'].mean():.1f}, "
          f"meta {ultimos['llega_meta'].mean():.0%}")
    print(f"Guardado en {carpeta}/")
    metodo = ("Double " if config["hiperparametros"]["double"] else "") + \
             ("DQN-MLP" if config["red"]["tipo"] == "mlp" else "DQN")
    dibujar_curvas(historial, os.path.join(carpeta, "curvas.png"), mostrar, metodo)
    return historial


def dibujar_curvas(historial: pd.DataFrame, ruta: str, mostrar: bool, metodo: str = "DQN") -> None:
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ventana = 50
    x = historial["paso"]
    test = historial.dropna(subset=["test_retorno"])
    fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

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

    # Sobreestimación: lo que la red cree que vale (Q) frente a lo que de verdad obtiene (retorno descontado)
    axs[2].plot(test["paso"], test["test_q_predicho"], "o-", color="tab:purple", ms=3, label="Q predicho")
    axs[2].plot(test["paso"], test["test_retorno_real"], "o-", color="tab:gray", ms=3,
                label="retorno descontado real")
    axs[2].set_ylabel("valor (test en línea)")
    axs[2].legend(fontsize=8)

    axs[3].plot(x, historial["epsilon"], color="tab:purple", lw=2)
    axs[3].set_ylabel("epsilon")
    axs[3].set_xlabel("paso de entrenamiento")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{metodo}: curvas de aprendizaje")
    plt.tight_layout()
    fig.savefig(ruta, dpi=110)
    if mostrar:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenar DQN / DQN-MLP / Double DQN.")
    parser.add_argument("--config", default="configs/dqn_mlp.yaml")
    parser.add_argument("--tramo", default="configs/tramo.yaml")
    parser.add_argument("--seed", type=int, default=None, help="sustituye a la semilla del YAML")
    parser.add_argument("--pasos", type=int, default=None, help="sustituye al presupuesto de pasos del YAML")
    parser.add_argument("--lr", type=float, default=None, help="sustituye a la tasa de aprendizaje")
    parser.add_argument("--objetivo-cada", type=int, default=None, help="sustituye a la frecuencia de la red objetivo")
    parser.add_argument("--double", action="store_true", help="Double DQN")
    parser.add_argument("--mejor", action="store_true",
                        help="guardar además el mejor modelo del entrenamiento (modelo_mejor), no solo el final")
    parser.add_argument("--nombre", default=None, help="subcarpeta de resultados (por defecto s<semilla>)")
    parser.add_argument("--mostrar", action="store_true", help="enseñar la figura al acabar")
    args = parser.parse_args()

    config = copy.deepcopy(cargar_config(args.config))
    if args.seed is not None:
        config["semilla"] = args.seed
    if args.pasos is not None:
        config["pasos"] = args.pasos
    if args.lr is not None:
        config["hiperparametros"]["lr"] = args.lr
    if args.objetivo_cada is not None:
        config["hiperparametros"]["objetivo_cada"] = args.objetivo_cada
    if args.double:
        config["hiperparametros"]["double"] = True
    base = Path(config["resultados"])
    if config["hiperparametros"]["double"]:
        base = base.parent / f"double_{base.name}"         # results/metodos/dqn -> results/metodos/double_dqn
    nombre = args.nombre or f"s{config['semilla']}"
    entrenar(config, cargar_config(args.tramo), str(base / nombre), args.mostrar, mejor=args.mejor)


if __name__ == "__main__":
    main()
