"""Comprueba la clase EpsilonGreedy y dibuja cómo baja epsilon con cada tipo de decaimiento.

Equivalente a epsilon_greedy_tests.py de las prácticas, con comprobaciones automáticas añadidas.

Uso:  python scripts/comprobar_scripts/probar_epsilon.py              (muestra la figura)
      python scripts/comprobar_scripts/probar_epsilon.py --guardar    (y la guarda en results/figuras/)
"""
# ε decide cómo elige las acciones mientras aprende // cada vez va bajando, asi si selecciona algo 
# con buena recompensa no se queda ahí, va variando

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Permite importar el paquete src/ al ejecutar el script desde la carpeta del repositorio.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.epsilon_greedy import EpsilonGreedy  # noqa: E402

TOTAL = 1000
OBJETIVO = 0.25
EPS_MAX, EPS_MIN = 1.0, 0.05


def comprobar(condicion: bool, mensaje: str) -> None:
    print(f"  [{'OK' if condicion else 'FALLO'}] {mensaje}")
    if not condicion:
        raise SystemExit("Alguna comprobación ha fallado.")


def pruebas() -> None:
    print("Comprobaciones:")
    for tipo in ("lineal", "geometrica"):
        eps = EpsilonGreedy(EPS_MAX, EPS_MIN, total=TOTAL, percentage_target=OBJETIVO, tipo=tipo, seed=0)
        comprobar(eps.epsilon == EPS_MAX, f"{tipo}: empieza en epsilon_max ({eps.epsilon})")
        for _ in range(eps.n_objetivo):
            eps.step()
        comprobar(np.isclose(eps.epsilon, EPS_MIN),
                  f"{tipo}: llega a epsilon_min en el {OBJETIVO:.0%} del total (step {eps.k})")
        for _ in range(TOTAL - eps.k):
            eps.step()
        comprobar(eps.epsilon == EPS_MIN, f"{tipo}: se queda en epsilon_min hasta el final")

    # La frecuencia real de exploración coincide con epsilon
    for valor in (0.1, 0.5, 0.9):
        eps = EpsilonGreedy(valor, valor, total=1, seed=1)
        frecuencia = np.mean([eps.random_action() for _ in range(100_000)])
        comprobar(abs(frecuencia - valor) < 0.01,
                  f"con epsilon={valor} explora el {frecuencia:.3f} de las veces")

    # Desempate aleatorio: con todos los Q iguales, las 5 acciones salen por igual
    eps = EpsilonGreedy(0.0, 0.0, total=1, seed=2)
    cuentas = np.bincount([eps.accion_voraz(np.zeros(5)) for _ in range(50_000)], minlength=5)
    comprobar(cuentas.min() > 0.18 * cuentas.sum(),
              f"empate en Q: reparte las 5 acciones {cuentas.tolist()} (np.argmax daría siempre la 0)")
    comprobar(eps.accion_voraz([0.0, 3.0, 1.0, 3.5, -2.0]) == 3, "sin empate elige la de mayor Q")

    # Reproducibilidad: misma semilla, mismas decisiones
    a = EpsilonGreedy(0.5, 0.5, total=1, seed=42)
    b = EpsilonGreedy(0.5, 0.5, total=1, seed=42)
    q = np.array([1.0, 2.0, 0.5, 2.0, 0.0])
    comprobar([a.elegir_accion(q) for _ in range(200)] == [b.elegir_accion(q) for _ in range(200)],
              "con la misma semilla se repiten exactamente las mismas acciones")


def figura(guardar: bool) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    pasos = np.arange(TOTAL + 1)
    for tipo, color in (("lineal", "tab:blue"), ("geometrica", "tab:orange")):
        eps = EpsilonGreedy(EPS_MAX, EPS_MIN, total=TOTAL, percentage_target=OBJETIVO, tipo=tipo)
        axs[0].plot(pasos, [eps.valor_en(k) for k in pasos], color=color, lw=2, label=tipo)
    axs[0].axvline(OBJETIVO * TOTAL, color="gray", ls="--", lw=1)
    axs[0].set_title(f"Tipos de decaimiento (percentage_target = {OBJETIVO})")

    for objetivo, color in ((0.1, "tab:green"), (0.25, "tab:blue"), (0.5, "tab:purple"), (0.8, "tab:red")):
        eps = EpsilonGreedy(EPS_MAX, EPS_MIN, total=TOTAL, percentage_target=objetivo, tipo="lineal")
        axs[1].plot(pasos, [eps.valor_en(k) for k in pasos], color=color, lw=2,
                    label=f"percentage_target = {objetivo}")
    axs[1].set_title("Decaimiento lineal con distinto percentage_target")

    for ax in axs:
        ax.set_xlabel("llamadas a step() (episodios o pasos)")
        ax.axhline(EPS_MIN, color="gray", ls=":", lw=1)
        ax.legend()
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("epsilon (probabilidad de explorar)")
    fig.suptitle(f"EpsilonGreedy: de {EPS_MAX} a {EPS_MIN} en un total de {TOTAL}")
    plt.tight_layout()
    if guardar:
        os.makedirs(os.path.join("results", "figuras"), exist_ok=True)
        ruta = os.path.join("results", "figuras", "epsilon_greedy.png")
        fig.savefig(ruta, dpi=110)
        print(f"Figura guardada en {ruta}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probar la clase EpsilonGreedy.")
    parser.add_argument("--guardar", action="store_true", help="guardar la figura en results/figuras/")
    args = parser.parse_args()
    pruebas()
    figura(args.guardar)
