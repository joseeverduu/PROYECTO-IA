"""Test (evaluación voraz) de uno o varios PPO ya entrenados. Igual que dqn_test.py.

Para cada carpeta creada por ppo_train.py carga la red y la configuración, juega los episodios de test
(semillas de configs/tramo.yaml, las mismas que todos los agentes) eligiendo SIEMPRE la acción más
probable, y guarda test_episodios.csv y test_resumen.json. Con VARIAS carpetas (distintas semillas de
entrenamiento) guarda además el resultado del método: test_semillas.csv y test_resumen_semillas.json.

Uso:  python scripts/ppo_scripts/ppo_test.py --carpeta results/metodos/ppo/final/s0
      python scripts/ppo_scripts/ppo_test.py --carpeta "results/metodos/ppo/final/s*"             (todas las semillas)
      python scripts/ppo_scripts/ppo_test.py --carpeta results/metodos/ppo/final/s0 --ver --validacion   (verlo conducir)
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.ppo import PPO  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import guardar, guardar_resumen_metodo, imprimir, resumir  # noqa: E402


def probar(carpeta: str, args) -> dict | None:
    """Test de UN agente (una carpeta). Devuelve su resumen (o None si solo se ha visto)."""
    config = cargar_config(os.path.join(carpeta, "config.yaml"))   # la usada al entrenar
    config_ppo, config_tramo = config["ppo"], config["tramo"]
    ev = dict(config_tramo["evaluacion"])
    nombre_salida = "test"
    if args.validacion:
        ev["semilla_inicial"] = config_ppo["test_en_linea"]["semilla_test"]
        nombre_salida = "validacion"
    if not torch.cuda.is_available():
        config_ppo["dispositivo"] = "cpu"

    env = crear_entorno(config_tramo, observacion=config_ppo["observacion"],
                        render_mode="human" if args.ver else None)
    agente = PPO(env, config_ppo, seed=config_ppo["semilla"])
    agente.read_model(os.path.join(carpeta, "modelo.pt"))

    episodios = args.episodios or (3 if args.ver else ev["episodios"])
    print(f"\n{nombre_salida.capitalize()} de {carpeta} (PPO): {episodios} episodios voraces, "
          f"semillas desde {ev['semilla_inicial']}")
    filas = agente.test(episodios, ev["semilla_inicial"])
    env.close()
    resumen = resumir(filas)
    imprimir(f"semilla {config_ppo['semilla']}", resumen)
    if args.ver:
        for f in filas:
            print(f"  episodio {f['episodio']}: {f['motivo_fin']} en {f['tiempo_s']:.2f} s, retorno {f['retorno']:.1f}")
        return None
    guardar(filas, resumen, carpeta, nombre_salida)
    resumen["semilla_entrenamiento"] = config_ppo["semilla"]
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description="Test de PPO.")
    parser.add_argument("--carpeta", nargs="+", default=["results/metodos/ppo/final/s0"],
                        help="una o varias carpetas creadas por ppo_train.py (admite comodines: .../s*)")
    parser.add_argument("--ver", action="store_true", help="ver al agente conducir (no guarda resultados)")
    parser.add_argument("--episodios", type=int, default=None, help="sustituye a los del YAML del tramo")
    parser.add_argument("--validacion", action="store_true",
                        help="evaluar con las semillas de VALIDACIÓN (decisiones intermedias) y no con las de test")
    args = parser.parse_args()

    carpetas = sorted({c for patron in args.carpeta for c in (glob.glob(patron) or [patron])})
    resumenes = [probar(c, args) for c in carpetas]
    if args.ver or len(carpetas) < 2:
        if not args.ver:
            print(f"\nResultados guardados en {carpetas[0]}/")
        return
    guardar_resumen_metodo("PPO", carpetas, resumenes, "validacion" if args.validacion else "test")


if __name__ == "__main__":
    main()
