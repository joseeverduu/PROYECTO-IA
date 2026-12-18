"""Evalúa los dos baselines (agente aleatorio y controlador heurístico) con la evaluación común.

Guarda en results/baselines/ un CSV por agente (una fila por episodio) y un JSON con el resumen.

Uso:  python scripts/evaluacion_scripts/evaluar_baselines.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.aleatorio import AgenteAleatorio  # noqa: E402
from src.agents.heuristico import ControladorHeuristico  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import evaluar, guardar, imprimir, resumir  # noqa: E402

CARPETA = "results/baselines"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluar los baselines.")
    parser.add_argument("--config", default="configs/tramo.yaml")
    args = parser.parse_args()

    config = cargar_config(args.config)
    ev = config["evaluacion"]
    # Ninguno de los dos necesita la imagen: el modo características es ~20 veces más rápido.
    env = crear_entorno(config, observacion="caracteristicas")
    agentes = {
        "aleatorio": AgenteAleatorio(seed=0).elegir_accion,
        "heuristico": ControladorHeuristico().elegir_accion,
    }
    print(f"Evaluación: {ev['episodios']} episodios, semillas {ev['semilla_inicial']} a "
          f"{ev['semilla_inicial'] + ev['episodios'] - 1}\n")
    for nombre, politica in agentes.items():
        filas = evaluar(env, politica, ev["episodios"], ev["semilla_inicial"])
        resumen = resumir(filas)
        guardar(filas, resumen, CARPETA, nombre)
        imprimir(nombre, resumen)
    print(f"\nResultados guardados en {CARPETA}/")


if __name__ == "__main__":
    main()
