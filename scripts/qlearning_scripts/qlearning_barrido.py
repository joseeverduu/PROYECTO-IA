"""Barrido de hiperparámetros de Q-learning discretizado: alpha x intervalos x semillas.

Para cada combinación lanza un entrenamiento completo (el mismo de qlearning_train.py) y, al
final, lee los historiales y calcula con el TEST EN LÍNEA (semillas de validación, nunca las de test):
    nota_exito      éxito medio del test en línea en el último 20 % del entrenamiento (la nota
                    con la que se elige: premia ser bueno Y estable, no un pico suelto)
    nota_retorno    lo mismo con el retorno
    tendencia       nota menos la del 20 % anterior. Claramente > 0: seguía mejorando (presupuesto corto)
    episodios_umbral  primer episodio en que la media de los últimos 5 tests llega al 50 % de éxito
                    (eficiencia en muestras; vacío si no lo alcanza)
Las reglas (umbral, ventana, 20 %) están en la sección 'metricas' de configs/qlearning.yaml y se
fijaron ANTES de lanzar el barrido.

Los entrenamientos se lanzan en paralelo (un proceso por entrenamiento, cada uno usa 1 núcleo).
Es reanudable: si se corta, al volver a lanzarlo se salta los entrenamientos ya terminados.

Guarda en results/metodos/qlearning/barrido/:
    combinaciones/a<alpha>_i<intervalos>_s<semilla>/   cada entrenamiento (historial, curvas, log...)
    runs.csv              una fila por entrenamiento
    configuraciones.csv   una fila por combinación (media y desviación de sus semillas), ordenada
    mapas_calor.png       nota de éxito, nota de retorno y episodios hasta el umbral
    curvas.png            éxito del test en línea de cada combinación a lo largo del entrenamiento

Uso:  python scripts/qlearning_scripts/qlearning_barrido.py                    (barrido completo, 10 procesos)
      python scripts/qlearning_scripts/qlearning_barrido.py --procesos 12
      python scripts/qlearning_scripts/qlearning_barrido.py --solo-analizar    (rehacer tablas y figuras sin entrenar)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # cada proceso, un hilo (hay muchos en paralelo)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qlearning_train import entrenar  # noqa: E402
from src.envs.tramo_wrapper import cargar_config  # noqa: E402

ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.5]
INTERVALOS = [3, 5, 7, 9, 11]
SEMILLAS = [0, 1, 2]


def nombre_run(alpha: float, intervalos: int, semilla: int) -> str:
    return f"a{alpha:g}_i{intervalos}_s{semilla}"


def terminado(carpeta: Path) -> bool:
    return (carpeta / "historial.csv").exists() and (carpeta / "coste.json").exists()


def lanzar_uno(config_q: dict, config_tramo: dict, carpeta: str) -> str:
    """Un entrenamiento (se ejecuta en un proceso aparte). Lo que imprime va a log.txt."""
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, "log.txt"), "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        entrenar(config_q, config_tramo, carpeta, mostrar=False, barra=False)
    return carpeta


# ====================================================================== métricas de un entrenamiento
def metricas_run(historial: pd.DataFrame, m: dict) -> dict:
    """Nota, tendencia y episodios hasta el umbral a partir del test en línea de un historial."""
    total = len(historial)
    test = historial.dropna(subset=["test_exito"]).copy()
    test["ep"] = test["episodio"] + 1                       # episodios jugados al hacer el test
    f = m["fraccion_final"]
    final = test[test["ep"] > total * (1 - f)]
    anterior = test[(test["ep"] > total * (1 - 2 * f)) & (test["ep"] <= total * (1 - f))]
    media_movil = test["test_exito"].rolling(m["ventana_umbral"]).mean()
    alcanzado = test.loc[media_movil >= m["umbral_exito"], "ep"]
    return {
        "nota_exito": final["test_exito"].mean(),
        "nota_exito_std": final["test_exito"].std(ddof=0),   # oscilación dentro del tramo final
        "nota_retorno": final["test_retorno"].mean(),
        "tendencia": final["test_exito"].mean() - anterior["test_exito"].mean(),
        "episodios_umbral": float(alcanzado.iloc[0]) if len(alcanzado) else np.nan,
        "exito_ultimo_test": test["test_exito"].iloc[-1],
    }


def analizar(carpeta_barrido: Path, m: dict) -> pd.DataFrame | None:
    filas, curvas = [], {}
    for carpeta in sorted((carpeta_barrido / "combinaciones").glob("*")):
        if not (carpeta.is_dir() and terminado(carpeta)):
            continue
        with open(carpeta / "config.yaml", encoding="utf-8") as fh:
            cq = yaml.safe_load(fh)["qlearning"]
        with open(carpeta / "coste.json", encoding="utf-8") as fh:
            coste = json.load(fh)
        historial = pd.read_csv(carpeta / "historial.csv")
        clave = (cq["hiperparametros"]["alpha"], cq["discretizacion"]["intervalos"])
        filas.append({"run": carpeta.name, "alpha": clave[0], "intervalos": clave[1], "semilla": cq["semilla"],
                      **metricas_run(historial, m), "minutos": coste["minutos"], "pasos": coste["pasos"],
                      "estados_visitados_pct": 100 * coste["estados_visitados"] / coste["estados_totales"]})
        test = historial.dropna(subset=["test_exito"])
        curvas.setdefault(clave, []).append(pd.Series(test["test_exito"].values, index=test["episodio"].values + 1))
    if not filas:
        print("No hay entrenamientos terminados todavía.")
        return None

    runs = pd.DataFrame(filas)
    runs.to_csv(carpeta_barrido / "runs.csv", index=False)
    configs = (runs.groupby(["alpha", "intervalos"])
               .agg(semillas=("semilla", "count"),
                    nota_exito=("nota_exito", "mean"), nota_exito_std=("nota_exito", "std"),
                    nota_retorno=("nota_retorno", "mean"), nota_retorno_std=("nota_retorno", "std"),
                    tendencia=("tendencia", "mean"),
                    episodios_umbral=("episodios_umbral", "mean"),
                    semillas_con_umbral=("episodios_umbral", "count"),
                    estados_visitados_pct=("estados_visitados_pct", "mean"),
                    minutos=("minutos", "mean"), pasos=("pasos", "mean"))
               .reset_index()
               .sort_values(["nota_exito", "nota_retorno"], ascending=False))
    configs.to_csv(carpeta_barrido / "configuraciones.csv", index=False)

    dibujar_mapas(configs, carpeta_barrido / "mapas_calor.png", m)
    dibujar_curvas(curvas, configs, carpeta_barrido / "curvas.png", runs, m)
    imprimir_resumen(runs, configs, m)
    return configs


# ====================================================================== figuras
def dibujar_mapas(configs: pd.DataFrame, ruta: Path, m: dict) -> None:
    alphas = sorted(configs["alpha"].unique())
    intervalos = sorted(configs["intervalos"].unique())
    paneles = [
        ("nota_exito", "nota_exito_std", f"Éxito medio en el último {m['fraccion_final']:.0%}", "{:.0%}", "Blues"),
        ("nota_retorno", "nota_retorno_std", f"Retorno medio en el último {m['fraccion_final']:.0%}", "{:.0f}", "Blues"),
        ("episodios_umbral", None, f"Episodios hasta {m['umbral_exito']:.0%} de éxito (menos = más rápido)",
         "{:.0f}", "Blues_r"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax, (col, col_std, titulo, fmt, cmap) in zip(axs, paneles):
        tabla = configs.pivot(index="alpha", columns="intervalos", values=col).reindex(index=alphas, columns=intervalos)
        img = ax.imshow(tabla.values, cmap=cmap, aspect="auto")
        fig.colorbar(img, ax=ax, shrink=0.85)
        rango = np.nanmax(tabla.values) - np.nanmin(tabla.values) if np.isfinite(tabla.values).any() else 0
        for i, a in enumerate(alphas):
            for j, n in enumerate(intervalos):
                v = tabla.loc[a, n]
                if np.isnan(v):
                    texto = "no llega" if col == "episodios_umbral" else "—"
                    claro = False
                else:
                    texto = fmt.format(v)
                    if col_std:
                        s = configs[(configs.alpha == a) & (configs.intervalos == n)][col_std].iloc[0]
                        if np.isfinite(s):
                            texto += "\n± " + fmt.format(s)
                    # texto blanco sobre las celdas oscuras
                    norm = (v - np.nanmin(tabla.values)) / rango if rango else 0.5
                    claro = norm > 0.55 if cmap == "Blues" else norm < 0.45
                ax.text(j, i, texto, ha="center", va="center", fontsize=8.5,
                        color="white" if claro else "#1a1a1a")
        ax.set_xticks(range(len(intervalos)), intervalos)
        ax.set_yticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_xlabel("intervalos por característica")
        ax.set_ylabel("alpha (tasa de aprendizaje)")
        ax.set_title(titulo, fontsize=10)
    mejor = configs.iloc[0]
    fig.suptitle(f"Barrido de Q-learning (media de {int(configs['semillas'].max())} semillas, test en línea "
                 f"con semillas de validación). Mejor: alpha={mejor.alpha:g}, {int(mejor.intervalos)} intervalos")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def dibujar_curvas(curvas: dict, configs: pd.DataFrame, ruta: Path, runs: pd.DataFrame, m: dict) -> None:
    alphas = sorted(configs["alpha"].unique())
    intervalos = sorted(configs["intervalos"].unique())
    mejor = (configs.iloc[0]["alpha"], configs.iloc[0]["intervalos"])
    total = max(s.index.max() for lista in curvas.values() for s in lista)   # episodios del entrenamiento
    fig, axs = plt.subplots(len(alphas), len(intervalos), figsize=(3.2 * len(intervalos), 2.4 * len(alphas)),
                            sharex=True, sharey=True, squeeze=False)
    for i, a in enumerate(alphas):
        for j, n in enumerate(intervalos):
            ax = axs[i][j]
            ax.axvspan(total * (1 - m["fraccion_final"]), total, color="#eeeeee", zorder=0)
            ax.axhline(m["umbral_exito"], color="#999999", lw=0.8, ls="--", zorder=1)
            lista = curvas.get((a, n), [])
            suavizadas = [s.rolling(m["ventana_umbral"], min_periods=1).mean() for s in lista]
            for s in suavizadas:
                ax.plot(s.index, s.values, color="#9ecae1", lw=0.8, zorder=2)
            if suavizadas:
                media = pd.concat(suavizadas, axis=1).mean(axis=1)
                color = "#08519c" if (a, n) != mejor else "#d94801"
                ax.plot(media.index, media.values, color=color, lw=2, zorder=3)
            if (a, n) == mejor:
                for lado in ax.spines.values():
                    lado.set_edgecolor("#d94801")
                    lado.set_linewidth(2)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(f"{n} intervalos", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"alpha={a:g}\néxito", fontsize=9)
            if i == len(alphas) - 1:
                ax.set_xlabel("episodio", fontsize=9)
    fig.suptitle(f"Éxito del test en línea (media móvil de {m['ventana_umbral']} tests). Fino: cada semilla; "
                 f"grueso: su media.\nNaranja: la mejor combinación. Gris: último {m['fraccion_final']:.0%} "
                 f"(la nota); línea discontinua: umbral {m['umbral_exito']:.0%}", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def imprimir_resumen(runs: pd.DataFrame, configs: pd.DataFrame, m: dict) -> None:
    print(f"\n{len(runs)} entrenamientos terminados, {len(configs)} combinaciones.\n")
    print("Las 5 mejores combinaciones (por éxito medio en el último "
          f"{m['fraccion_final']:.0%} del entrenamiento, media de sus semillas):")
    cols = ["alpha", "intervalos", "semillas", "nota_exito", "nota_exito_std", "nota_retorno",
            "tendencia", "episodios_umbral", "estados_visitados_pct"]
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(configs[cols].head(5).to_string(index=False))
    mejor = configs.iloc[0]
    print(f"\nMejor: alpha={mejor.alpha:g}, {int(mejor.intervalos)} intervalos -> éxito {mejor.nota_exito:.0%} "
          f"± {mejor.nota_exito_std:.0%}, retorno {mejor.nota_retorno:.0f}")
    if mejor.tendencia > 0.05:
        print(f"  OJO: su éxito seguía subiendo al final (+{mejor.tendencia:.0%} respecto al tramo anterior): "
              "el presupuesto de episodios puede haberse quedado corto.")
    else:
        print(f"  Tendencia al final: {mejor.tendencia:+.0%} (sin subida clara: el presupuesto basta).")
    if np.isfinite(mejor.episodios_umbral):
        print(f"  Alcanza el {m['umbral_exito']:.0%} de éxito hacia el episodio {mejor.episodios_umbral:.0f} "
              f"({int(mejor.semillas_con_umbral)} de {int(mejor.semillas)} semillas)")


# ====================================================================== main
def main() -> None:
    parser = argparse.ArgumentParser(description="Barrido de hiperparámetros de Q-learning discretizado.")
    parser.add_argument("--config", default="configs/qlearning.yaml")
    parser.add_argument("--tramo", default="configs/tramo.yaml")
    parser.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    parser.add_argument("--intervalos", type=int, nargs="+", default=INTERVALOS)
    parser.add_argument("--semillas", type=int, nargs="+", default=SEMILLAS)
    parser.add_argument("--episodios", type=int, default=None, help="sustituye a los del YAML (solo para pruebas)")
    parser.add_argument("--procesos", type=int, default=10, help="entrenamientos a la vez (1 núcleo cada uno)")
    parser.add_argument("--carpeta", default="results/metodos/qlearning/barrido")
    parser.add_argument("--solo-analizar", action="store_true", help="no entrena: solo tablas y figuras")
    args = parser.parse_args()

    base_q = cargar_config(args.config)
    config_tramo = cargar_config(args.tramo)
    if args.episodios is not None:
        base_q["episodios"] = args.episodios
    m = base_q["metricas"]
    carpeta_barrido = Path(args.carpeta)
    carpeta_barrido.mkdir(parents=True, exist_ok=True)

    if not args.solo_analizar:
        pendientes = []
        # Orden: semilla por fuera, así cada "vuelta" completa todas las combinaciones con una semilla
        # (si hay que cortar antes, quedan todas las combinaciones con al menos 1-2 semillas).
        for semilla in args.semillas:
            for n in args.intervalos:
                for a in args.alphas:
                    carpeta = carpeta_barrido / "combinaciones" / nombre_run(a, n, semilla)
                    if terminado(carpeta):
                        continue
                    cq = copy.deepcopy(base_q)
                    cq["semilla"] = semilla
                    cq["hiperparametros"]["alpha"] = a
                    cq["discretizacion"]["intervalos"] = n
                    pendientes.append((cq, config_tramo, str(carpeta)))
        total = len(args.alphas) * len(args.intervalos) * len(args.semillas)
        print(f"Barrido: {len(args.alphas)} alphas x {len(args.intervalos)} intervalos x {len(args.semillas)} "
              f"semillas = {total} entrenamientos de {base_q['episodios']} episodios. "
              f"Ya hechos: {total - len(pendientes)}. Pendientes: {len(pendientes)}. Procesos: {args.procesos}.")
        t0 = time.perf_counter()
        hechos = 0
        with ProcessPoolExecutor(max_workers=args.procesos) as ejecutor:
            futuros = {ejecutor.submit(lanzar_uno, *p): p[2] for p in pendientes}
            for futuro in as_completed(futuros):
                hechos += 1
                horas = (time.perf_counter() - t0) / 3600
                try:
                    futuro.result()
                    estado = "ok"
                except Exception as e:                      # un fallo no para el resto del barrido
                    estado = f"ERROR: {e!r} (mira su log.txt)"
                resto = horas / hechos * (len(pendientes) - hechos)
                print(f"[{hechos}/{len(pendientes)}] {Path(futuros[futuro]).name} {estado} | "
                      f"{horas:.2f} h transcurridas, quedan ~{resto:.1f} h", flush=True)

    analizar(carpeta_barrido, m)
    print(f"\nResultados en {carpeta_barrido}/ (runs.csv, configuraciones.csv, mapas_calor.png, curvas.png)")


if __name__ == "__main__":
    main()
