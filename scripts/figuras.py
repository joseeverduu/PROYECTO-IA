"""Genera TODAS las figuras y tablas de la memoria a partir de los resultados ya guardados.

No entrena ni repite ningún test: lee los CSV y JSON de results/. Solo dos figuras usan el entorno unos
segundos: F1 (dibujar el tramo) y A3 (repetir UN episodio de DQN para ver sus valores Q).

Guarda en results/figuras/ cada figura en PDF (para LaTeX) y PNG, y cada tabla en CSV y .tex (booktabs):
    F1_entorno          el tramo y lo que ve la red
    F2_barridos         barridos de Q-learning (alpha x intervalos) y de DQN-MLP (lr y copia de la red)
    F3_aprendizaje      curvas de aprendizaje de los 5 métodos y los baselines
    F4_politica         política aprendida por Q-learning
    F5_test             éxito por semilla y motivos de fin en el test
    A1_sensibilidad     (anexo) comprobación de lr y de la copia de la red en DQN
    A2_sobreestimacion  (anexo) Q predicho frente a retorno real, DQN y Double DQN
    A3_coche_parado     (anexo) valores Q de DQN cuando el coche se queda parado
    A4_recorte          (anexo) mejor Q según la posición lateral, sin y con recorte (DQN-MLP)
    T1_hiperparametros  valores usados y su origen
    T2_final            métricas del test de todos los métodos
    T3_generalizacion   vueltas completas a 50 circuitos nuevos (lee la tabla de generalizacion_resumen.py)

En todas, la desviación es ENTRE semillas de entrenamiento (poblacional, ddof=0), como en src/evaluacion.py.

Uso:  python scripts/figuras.py                  (todo)
      python scripts/figuras.py F3 T2            (solo esas)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.dqn import DQN  # noqa: E402
from src.agents.heuristico import ControladorHeuristico  # noqa: E402
from src.agents.redes import crear_red  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import ACCION_DERECHA, ACCION_IZQUIERDA  # noqa: E402

R = Path("results")
SALIDA = R / "figuras"
ANCHO = 6.3                     # pulgadas: ancho del texto en un A4 con márgenes de 2,5 cm

# Un color y un trazo por método, los mismos en todas las figuras. Los cinco se distinguen también con daltonismo
# (comprobado para todas las parejas) y el trazo ayuda si se imprime en gris.
METODOS = {
    "Q-learning": dict(carpetas=[R / f"qlearning/final/a0.05_i5_s{s}" for s in range(5)], color="#f2a600", trazo="-"),
    "DQN-MLP": dict(carpetas=[R / f"dqn_mlp/final/s{s}" for s in range(5)], color="#008a17", trazo="-."),
    "DQN": dict(carpetas=[R / f"dqn/final/s{s}" for s in range(5)], color="#00b894", trazo="-"),
    "Double DQN": dict(carpetas=[R / f"double_dqn/final/s{s}" for s in range(5)], color="#ec4647", trazo="--"),
    "PPO": dict(carpetas=[R / f"ppo/final/s{s}" for s in range(5)], color="#257de0", trazo="-"),
}
BASELINES = {"Aleatorio": R / "baselines/aleatorio_resumen.json", "Heurístico": R / "baselines/heuristico_resumen.json"}
TINTA, GRIS, REJILLA = "#222222", "#6b6b6b", "#e4e4e4"
AZULES = LinearSegmentedColormap.from_list("azules", ["#eef5fe", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"])

# Regla de eficiencia, fijada ANTES de los barridos (sección 'metricas' de los YAML)
UMBRAL, VENTANA = 0.5, 5        # primer paso en que la media de los últimos 5 tests en línea llega al 50 %

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS,
    "text.color": TINTA, "axes.labelcolor": TINTA, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "lines.solid_capstyle": "round",
})


# ====================================================================== utilidades
def leer_json(ruta) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def leer_yaml(ruta) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def historial(carpeta) -> pd.DataFrame:
    h = pd.read_csv(Path(carpeta) / "historial.csv")
    if "paso" not in h:                          # Q-learning se cuenta en episodios: se pasa a pasos
        h["paso"] = h["pasos"].cumsum()
    return h


def tests_en_linea(carpeta) -> pd.DataFrame:
    return historial(carpeta).dropna(subset=["test_exito"])


def pasos_umbral(carpeta) -> float:
    t = tests_en_linea(carpeta)
    ok = t.loc[t["test_exito"].rolling(VENTANA).mean() >= UMBRAL, "paso"]
    return float(ok.iloc[0]) if len(ok) else np.nan


def en_rejilla(curvas: list, log: bool = False, n: int = 400):
    """Lleva las curvas (x, y) de varias semillas a los mismos pasos y devuelve x, media y desviación.
    Solo donde hay datos de TODAS las semillas."""
    ini, fin = max(x.iloc[0] for x, _ in curvas), min(x.iloc[-1] for x, _ in curvas)
    x = np.geomspace(ini, fin, n) if log else np.linspace(ini, fin, n)
    ys = np.array([np.interp(x, cx, cy) for cx, cy in curvas])
    return x, ys.mean(0), ys.std(0)


def guardar_figura(fig, nombre: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(SALIDA / f"{nombre}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def num(x, dec: int = 1) -> str:
    """Número con coma decimal y punto de millares, como en español (1.273,5)."""
    if x is None or pd.isna(x):
        return "—"
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def media_std(v, dec: int = 1) -> str:
    v = [x for x in v if x is not None and not pd.isna(x)]
    return f"{num(np.mean(v), dec)} ± {num(np.std(v), dec)}" if v else "—"


def guardar_tabla(df: pd.DataFrame, nombre: str, columnas: str) -> None:
    df.to_csv(SALIDA / f"{nombre}.csv", index=False, encoding="utf-8-sig")     # utf-8-sig: Excel lee las tildes

    def tex(x) -> str:
        for a, b in (("%", r"\%"), ("_", r"\_"), ("±", r"$\pm$"), ("−", "$-$"), ("—", "--"), ("γ", r"$\gamma$"),
                     ("λ", r"$\lambda$"), ("ε", r"$\varepsilon$"), ("α", r"$\alpha$"), ("→", r"$\to$"), ("×", r"$\times$")):
            x = str(x).replace(a, b)
        return x
    lineas = [rf"\begin{{tabular}}{{{columnas}}}", r"\toprule", " & ".join(rf"\textbf{{{tex(c)}}}" for c in df) + r" \\",
              r"\midrule"] + [" & ".join(tex(v) for v in fila) + r" \\" for fila in df.values] + [r"\bottomrule", r"\end{tabular}"]
    (SALIDA / f"{nombre}.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(df.to_string(index=False))


# ====================================================================== figuras de la memoria
def F1_entorno() -> None:
    config = cargar_config()
    ini, fin = config["circuito"]["inicio"], config["circuito"]["meta"]
    env = crear_entorno(config, observacion="imagen")
    obs, _ = env.reset(seed=0, options={"centrado": True})
    pista = np.array([c[2:4] for c in env.base.track])
    conductor = ControladorHeuristico()
    while env._casilla_cercana(np.array(env.base.car.hull.position)) < 141:      # hasta la entrada de la horquilla
        obs, *_ = env.step(conductor.elegir_accion(env._caracteristicas()))
    env.close()

    fig = plt.figure(figsize=(ANCHO, 2.5))
    rejilla = fig.add_gridspec(2, 3, width_ratios=[2.15, 1, 1], wspace=0.08, hspace=0.28)
    ax = fig.add_subplot(rejilla[:, 0])
    cerrada = np.vstack([pista, pista[:1]])
    ax.plot(*cerrada.T, color="#d9d9d9", lw=3, label="resto del circuito")
    ax.plot(*pista[ini:fin + 1].T, color="#257de0", lw=4, label="tramo (103 casillas)")
    centro = pista[ini:fin + 1].mean(0)
    for nombre, a, b in (("C5", 115, 130), ("C6", 131, 141), ("C7", 144, 156), ("C8", 178, 184), ("C9", 185, 199)):
        p = pista[(a + b) // 2]
        cuerda = (pista[a] + pista[b]) / 2 - p                     # hacia el interior de la curva: rótulo al exterior
        d = -cuerda / max(np.linalg.norm(cuerda), 1e-6)
        ax.annotate(nombre, p + 17 * d, ha="center", va="center", fontsize=7.5)
    for i, texto, marca in ((ini, "salida", "o"), (fin, "meta", "s")):
        ax.plot(*pista[i], marca, color=TINTA, ms=6, mec="white", mew=1.2, zorder=5)
        d = pista[i] - centro
        ax.annotate(texto, pista[i], xytext=(9 if d[0] > 0 else -9, 6 if d[1] > 0 else -6), textcoords="offset points",
                    ha="left" if d[0] > 0 else "right", va="center", fontsize=7.5, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Circuito 1002 y tramo elegido", pad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, handlelength=1.5)
    for k in range(4):
        a = fig.add_subplot(rejilla[k // 2, 1 + k % 2])
        a.imshow(obs[k], cmap="gray", vmin=0, vmax=255)
        a.set_title(f"$t-{3 - k}$" if k < 3 else "$t$", fontsize=8, pad=2)
        a.axis("off")
    guardar_figura(fig, "F1_entorno")


def F2_barridos() -> None:
    """Arriba el éxito (criterio con el que se eligió, fijado antes) y abajo el retorno final."""
    fig, ejes = plt.subplots(2, 3, figsize=(ANCHO, 3.7), width_ratios=[1.25, 1, 1], sharex="col")
    q = pd.read_csv(R / "qlearning/barrido/configuraciones.csv")
    c, runs = (pd.read_csv(R / f"dqn_mlp/barrido/{n}.csv") for n in ("configuraciones", "runs"))
    for fila, (metrica, escala, nombre, maximo) in enumerate((("nota_exito", 100, "éxito (%)", 100),
                                                              ("nota_retorno", 1, "retorno", 1200))):
        a1, a2, a3 = ejes[fila]
        m = escala * q.pivot(index="alpha", columns="intervalos", values=metrica)
        a1.imshow(m.values, cmap=AZULES, vmin=0, vmax=maximo, aspect="auto")
        for (i, j), v in np.ndenumerate(m.values):
            a1.text(j, i, num(v, 0), ha="center", va="center", fontsize=7, color="white" if v > 0.45 * maximo else TINTA)
            if np.isclose(m.index[i], 0.05) and m.columns[j] == 5:
                a1.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=TINTA, lw=1.6))
        a1.set_xticks(range(m.shape[1]), m.columns)
        a1.set_yticks(range(m.shape[0]), [num(v, 2) for v in m.index])
        a1.grid(False)
        a1.set(title=f"Q-learning: {nombre}", ylabel="tasa de aprendizaje α")

        for ax, col, fijo, valor, elegido in ((a2, "lr", "objetivo_cada", 1000, 0.0005), (a3, "objetivo_cada", "lr", 0.0005, 1000)):
            d = c[np.isclose(c[fijo], valor)].sort_values(col)
            r = runs[np.isclose(runs[fijo], valor)]
            pos = {v: k for k, v in enumerate(d[col])}
            ax.plot([pos[v] for v in r[col]], escala * r[metrica], "o", color="#9dc8f7", ms=4, label="cada semilla")
            ax.plot(range(len(d)), escala * d[metrica], "-o", color="#2370cd", lw=1.8, ms=4.5, label="media (3 semillas)")
            ax.plot(pos[elegido], escala * d[d[col] == elegido][metrica], "o", ms=10, mfc="none", mec=TINTA, mew=1.2, label="elegido")
            textos = [f"{v:.5f}".rstrip("0").replace(".", ",") if col == "lr" else num(v, 0) for v in d[col]]
            ax.set_xticks(range(len(d)), textos, rotation=35, ha="right", rotation_mode="anchor")
            ax.set(ylim=(-0.05 * maximo, 1.05 * maximo), title=f"DQN-MLP: {nombre}")
    for ax, eje in zip(ejes[1], ("intervalos por característica", "lr de Adam", "pasos entre copias de la red")):
        ax.set_xlabel(eje)
    fig.align_xlabels(ejes[1])
    fig.tight_layout(w_pad=0.8)
    fig.legend(*ejes[0, 2].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.7, 0.02), ncol=3)
    guardar_figura(fig, "F2_barridos")


def F3_aprendizaje() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 2.75))
    for nombre, m in METODOS.items():
        entreno, test = [], []
        for c in m["carpetas"]:
            h = historial(c)
            r = h["retorno"].rolling(50).mean()
            entreno.append((h["paso"][r.notna()], r.dropna()))
            t = h.dropna(subset=["test_exito"])
            e = 100 * t["test_exito"].rolling(VENTANA, min_periods=1).mean()
            test.append((t["paso"], e))
        for ax, curvas in ((a1, entreno), (a2, test)):
            x, media, std = en_rejilla(curvas, log=True)
            tope = 100 if ax is a2 else np.inf
            ax.fill_between(x, np.maximum(media - std, 0 if ax is a2 else -np.inf), np.minimum(media + std, tope),
                            color=m["color"], alpha=0.13, lw=0)
            ax.plot(x, media, m["trazo"], color=m["color"], lw=1.8, label=nombre)
    base = {n: leer_json(r) for n, r in BASELINES.items()}
    for nombre, trazo in (("Heurístico", (0, (5, 2))), ("Aleatorio", (0, (1, 1.5)))):
        a1.axhline(base[nombre]["retorno_media"], color=TINTA, lw=1, ls=trazo, label=nombre)
        a2.axhline(100 * base[nombre]["tasa_exito"], color=TINTA, lw=1, ls=trazo)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlim(1e4, 4.2e6)
        ax.set_xlabel("pasos de entrenamiento (escala logarítmica)")
    a1.set(title="Entrenamiento (con exploración)", ylabel="retorno por episodio")
    a2.set(title="Test en línea (política voraz)", ylabel="episodios que llegan a meta (%)", ylim=(-3, 103))
    fig.tight_layout(w_pad=1.2)
    fig.legend(*a1.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=7,
               columnspacing=1.1, handlelength=2, title="media de 5 semillas; banda: ± 1 desviación entre semillas",
               title_fontsize=7.5)
    guardar_figura(fig, "F3_aprendizaje")


def F4_politica(semilla: int = 4, velocidad: int = 1, minimo: int = 1000) -> None:
    """Corte de la tabla Q de 4 dimensiones: posición lateral x rumbo para cada curvatura, en el intervalo de velocidad 10-27
    (la media del test es 16,6). Se usa la semilla de éxito mediano (s4, 96 %). Los estados con menos de
    'minimo' visitas van en blanco: su acción apenas está aprendida."""
    carpeta = METODOS["Q-learning"]["carpetas"][semilla]
    datos = np.load(carpeta / "modelo.npz")
    mejor, visitas = datos["q"].argmax(-1), datos["visitas"]
    simbolos = {0: ("·", "#ececec", "nada"), ACCION_IZQUIERDA: ("←", "#b6d5f8", "izquierda"),
                ACCION_DERECHA: ("→", "#fbd0b8", "derecha"), 3: ("▲", "#b5e8dc", "gas"), 4: ("■", "#f7b9b9", "freno")}
    titulos = ["curva cerrada\na la derecha", "curva suave\na la derecha", "recta", "curva suave\na la izquierda",
               "curva cerrada\na la izquierda"]
    n = mejor.shape[0]
    fig, ejes = plt.subplots(1, 5, figsize=(ANCHO, 1.95), sharey=True)
    # características con + = izquierda: se invierte para que la izquierda quede a la izquierda del dibujo;
    # las curvas se ordenan de izquierda a derecha igual
    for ax, k in zip(ejes, reversed(range(n))):
        for lat in range(n):
            for rumbo in range(n):
                x, y = n - 1 - lat, rumbo
                if visitas[lat, rumbo, velocidad, k] >= minimo:
                    s, color, _ = simbolos[int(mejor[lat, rumbo, velocidad, k])]
                    ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc=color, ec="white", lw=1.2))
                    ax.text(x, y, s, ha="center", va="center", fontsize=8, family="DejaVu Sans")
                else:
                    ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="white", ec=REJILLA, lw=0.6))
        ax.set(xlim=(-.5, n - .5), ylim=(-.5, n - .5), aspect="equal", title=titulos[k])
        ax.title.set_fontsize(7.5)
        ax.set_xticks([0, 2, 4], ["izda.", "centro", "dcha."], fontsize=6.5)
        ax.set_yticks([0, 2, 4], ["dcha.", "recto", "izda."], fontsize=6.5)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.spines[:].set_visible(False)
    ejes[0].set_ylabel("el coche apunta a...")
    fig.supxlabel("posición del coche en la pista", fontsize=8, y=0.09)
    marcas = [plt.Rectangle((0, 0), 1, 1, fc=c) for _, c, _ in simbolos.values()] + \
             [plt.Rectangle((0, 0), 1, 1, fc="white", ec="#bbbbbb", lw=0.6)]
    fig.legend(marcas, [f"{s} {t}" for s, _, t in simbolos.values()] + [f"menos de {num(minimo, 0)} visitas"], loc="upper center",
               bbox_to_anchor=(0.5, 0.06), ncol=6, prop={"family": "DejaVu Sans", "size": 7}, handlelength=1.2)
    fig.subplots_adjust(wspace=0.08, bottom=0.2)
    guardar_figura(fig, "F4_politica")


def F5_test() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 2.3), sharey=True, width_ratios=[1, 1.15])
    motivos = {"meta": ("llega a meta", "#dfe3e8"), "tiempo": ("se acaba el tiempo", "#6a4ce2"),
               "fuera_pista": ("sale de la pista", "#f47230"),
               "meta_sin_minimo": ("llega con < 90 % de las casillas", "#7d7d7d")}
    nombres = list(METODOS)[::-1]
    desvio = np.linspace(-0.26, 0.26, 5)           # las 5 semillas separadas en vertical: hay varias con el mismo valor
    for y, nombre in enumerate(nombres):
        episodios = [pd.read_csv(c / "test_episodios.csv") for c in METODOS[nombre]["carpetas"]]
        exito = [100 * e["llega_meta"].mean() for e in episodios]
        a1.plot([min(exito), max(exito)], [y, y], color="#cfcfcf", lw=1.2, zorder=1)
        a1.plot(exito, y + desvio, "o", color=METODOS[nombre]["color"], ms=5.5, mec="white", mew=0.8, zorder=3)
        a1.plot([np.mean(exito)] * 2, [y - 0.32, y + 0.32], color=TINTA, lw=1.6, zorder=2)
        todos = pd.concat(episodios)["motivo_fin"]     # 1 episodio de DQN (fin_carracing, 0,2 %) no se dibuja
        izquierda = 0.0
        for motivo, (_, color) in motivos.items():
            pct = 100 * (todos == motivo).mean()
            a2.barh(y, pct, left=izquierda, height=0.55, color=color, edgecolor="white", lw=1)
            if pct >= 6:
                a2.text(izquierda + pct / 2, y, f"{pct:.0f}", ha="center", va="center", fontsize=7,
                        color=TINTA if motivo in ("meta", "fuera_pista") else "white")
            izquierda += pct
    a1.axvline(100 * leer_json(BASELINES["Heurístico"])["tasa_exito"], color=TINTA, lw=1, ls=(0, (5, 2)), zorder=0)
    a1.set_yticks(range(len(nombres)), nombres)
    a1.set(xlim=(0, 104), title="Éxito de cada semilla (100 episodios)", xlabel="episodios que llegan a meta (%)")
    a2.set(xlim=(0, 100), title="Cómo acaban los 500 episodios", xlabel="episodios (%)")
    a1.grid(axis="y", visible=False)
    a2.grid(False)
    for ax in (a1, a2):
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=1)
    linea = lambda **k: plt.Line2D([], [], **k)  # noqa: E731
    fig.legend([linea(marker="o", ls="", color=GRIS, ms=5), linea(color=TINTA, lw=1.6), linea(color=TINTA, lw=1, ls="--")],
               ["una semilla", "media", "heurístico"], loc="upper center", bbox_to_anchor=(0.3, 0.03), ncol=3,
               columnspacing=1, handlelength=1.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for _, c in motivos.values()], [t for t, _ in motivos.values()],
               loc="upper center", bbox_to_anchor=(0.76, 0.03), ncol=2, columnspacing=1, handlelength=1.2)
    guardar_figura(fig, "F5_test")


# ====================================================================== figuras del anexo
def A1_sensibilidad() -> None:
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO, 2.4), sharey=True)
    s = R / "dqn/sensibilidad"
    base = R / "dqn/final/s0"
    grupos = (("Tasa de aprendizaje (lr)", (("0,00005", s / "lr5e-05_s0"), ("0,0001 (usado)", base), ("0,00025", s / "lr0.00025_s0"))),
              ("Pasos entre copias de la red", (("1.000", s / "c1000_s0"), ("5.000 (usado)", base), ("10.000", s / "c10000_s0"))))

    def curva(carpeta):
        t = tests_en_linea(carpeta)
        return t["paso"] / 1e6, 100 * t["test_exito"].rolling(VENTANA, min_periods=1).mean()
    for ax, (titulo, runs) in zip(ejes, grupos):
        for i in range(1, 5):
            ax.plot(*curva(R / f"dqn/final/s{i}"), color="#d0d0d0", lw=1,
                    label="usado, otras 4 semillas" if i == 1 else None)
        for (etiqueta, carpeta), color, trazo in zip(runs, ("#f47230", TINTA, "#257de0"), ("--", "-", "-.")):
            ax.plot(*curva(carpeta), trazo, color=color, lw=1.7, label=etiqueta)
        ax.set(title=titulo, xlabel="millones de pasos", ylim=(-3, 103))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, columnspacing=1)
        ax.xaxis.set_major_formatter(lambda v, _: num(v, 1))
    ejes[0].set_ylabel("éxito del test en línea (%)")
    fig.tight_layout(w_pad=1.2)
    guardar_figura(fig, "A1_sensibilidad")


def A2_sobreestimacion() -> None:
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO, 2.3), sharey=True)
    for ax, nombre in zip(ejes, ("DQN", "Double DQN")):
        for col, etiqueta, color, trazo in (("test_q_predicho", "Q que predice la red", METODOS[nombre]["color"], "-"),
                                            ("test_retorno_real", "retorno descontado real", TINTA, "--")):
            curvas = []
            for c in METODOS[nombre]["carpetas"]:
                t = tests_en_linea(c).dropna(subset=[col])
                curvas.append((t["paso"] / 1e6, t[col].rolling(VENTANA, min_periods=1).mean()))
            x, media, std = en_rejilla(curvas)
            ax.fill_between(x, media - std, media + std, color=color, alpha=0.12, lw=0)
            ax.plot(x, media, trazo, color=color, lw=1.8, label=etiqueta)
        ax.set(title=nombre, xlabel="millones de pasos")
        ax.set_xlim(0.2, 1.01)
        ax.xaxis.set_major_formatter(lambda v, _: num(v, 1))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    ejes[0].set_ylabel("valor medio por paso")
    fig.tight_layout(w_pad=1.2)
    guardar_figura(fig, "A2_sobreestimacion")


def A3_coche_parado(semilla_agente: int = 2, episodio: int = 4) -> None:
    carpeta = R / f"dqn/final/s{semilla_agente}"
    config = leer_yaml(carpeta / "config.yaml")
    if not torch.cuda.is_available():
        config["dqn"]["dispositivo"] = "cpu"
    env = crear_entorno(config["tramo"], observacion="imagen")
    agente = DQN(env, config["dqn"])
    agente.read_model(carpeta / "modelo.pt")
    obs, _ = env.reset(seed=config["tramo"]["evaluacion"]["semilla_inicial"] + episodio)
    filas, fin = [], False
    while not fin:
        q = agente.valores_q(obs)
        obs, _, terminado, cortado, info = env.step(int(q.argmax()))
        filas.append([*q, info["velocidad"]])
        fin = terminado or cortado
    env.close()
    print(f"   episodio {episodio} de DQN s{semilla_agente}: {info['motivo_fin']}, {info['casillas_pisadas']} casillas")
    datos = np.array(filas)
    quieto = int(np.max(np.nonzero(datos[:, 5] > 0.5)[0])) + 1       # primer paso a partir del cual ya no se mueve
    a, b = max(quieto - 35, 0), min(quieto + 35, len(datos))
    t = np.arange(a, b)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ANCHO * 0.75, 3), sharex=True, height_ratios=[1, 1.7])
    a1.plot(t, datos[a:b, 5], color=TINTA, lw=1.6)
    a1.set_ylabel("velocidad")
    estilos = {4: ("freno", "#ec4647", "-", 2.2), 3: ("gas", "#008a17", "-", 1.8), 0: ("nada", GRIS, ":", 1.4),
               ACCION_IZQUIERDA: ("izquierda", "#257de0", "--", 1.2), ACCION_DERECHA: ("derecha", "#f47230", "-.", 1.2)}
    for accion, (nombre, color, trazo, lw) in estilos.items():
        a2.plot(t, datos[a:b, accion], trazo, color=color, lw=lw, label=nombre)
    for ax in (a1, a2):
        ax.axvline(quieto, color=GRIS, lw=0.8, ls=(0, (4, 3)))
    a1.annotate("el coche se para", (quieto, datos[a:b, 5].max() * 0.85), xytext=(5, 0), textcoords="offset points", fontsize=7.5)
    a2.set(xlabel="paso del episodio", ylabel="valor Q")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=5, columnspacing=1, handlelength=1.8)
    fig.tight_layout(h_pad=0.5)
    guardar_figura(fig, "A3_coche_parado")


def A4_recorte() -> None:
    lateral = np.linspace(-15, 15, 601)
    fig, ax = plt.subplots(figsize=(ANCHO * 0.7, 2.4))
    for nombre, etiqueta, color, trazo in (("piloto_2M", "sin recorte", "#ec4647", "--"), ("piloto2_s0", "con recorte a ±2", "#257de0", "-")):
        carpeta = R / "dqn_mlp" / nombre
        red = crear_red(leer_yaml(carpeta / "config.yaml")["dqn"]["red"], (4,), 5)
        red.load_state_dict(torch.load(carpeta / "modelo.pt", map_location="cpu"))
        # coche recto, a velocidad media y en recta: solo cambia la posición lateral
        x = torch.tensor(np.column_stack([lateral, 0 * lateral, 0 * lateral + 30, 0 * lateral]), dtype=torch.float32)
        with torch.no_grad():
            ax.plot(lateral, red(x).max(1).values.numpy(), trazo, color=color, lw=1.8, label=etiqueta)
    ax.axvspan(-1, 1, color="#e9e9e9", lw=0, zorder=0)
    ax.text(0, 0.97, "pista", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5)
    ax.set(xlabel="posición lateral (1 = borde de la pista)", ylabel="mejor valor Q")
    ax.yaxis.set_major_formatter(lambda v, _: num(v, 0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    guardar_figura(fig, "A4_recorte")


# ====================================================================== tablas
def T1_hiperparametros() -> None:
    q, mlp, dqn, ppo = (leer_yaml(f"configs/{n}.yaml") for n in ("qlearning", "dqn_mlp", "dqn", "ppo"))
    hq, hm, hd, hp = (c["hiperparametros"] for c in (q, mlp, dqn, ppo))
    atari, barrido = "bibliografía (DQN en Atari)", "barrido (5 valores × 3 semillas)"
    cnn_ppo = "bibliografía (PPO en Atari)"
    g = lambda v: f"{v:.6f}".rstrip("0").replace(".", ",")  # noqa: E731
    filas = [
        ("Q-learning", "tasa de aprendizaje α", g(hq["alpha"]), "barrido (5 × 5 valores, 3 semillas)"),
        ("Q-learning", "intervalos por característica", q["discretizacion"]["intervalos"], "barrido (5 × 5 valores, 3 semillas)"),
        ("Q-learning", "episodios", num(q["episodios"], 0), "piloto"),
        ("DQN-MLP", "lr", g(hm["lr"]), barrido),
        ("DQN-MLP", "pasos entre copias de la red", num(hm["objetivo_cada"], 0), barrido),
        ("DQN-MLP", "tamaño del lote", hm["tamano_lote"], "valor habitual, no barrido"),
        ("DQN-MLP", "pasos de entrenamiento", num(mlp["pasos"], 0), "piloto"),
        ("DQN y Double DQN", "lr", g(hd["lr"]), atari + " + comprobación"),
        ("DQN y Double DQN", "pasos entre copias de la red", num(hd["objetivo_cada"], 0), "intermedio de los publicados + comprobación"),
        ("DQN y Double DQN", "tamaño del lote", hd["tamano_lote"], atari),
        ("DQN y Double DQN", "pasos de entrenamiento", num(dqn["pasos"], 0), "piloto"),
        ("PPO", "lr (baja hasta 0)", g(hp["lr"]), cnn_ppo),
        ("PPO", "clip (baja hasta 0)", g(hp["clip"]), cnn_ppo),
        ("PPO", "entornos × pasos por tanda", f"{hp['n_entornos']} × {hp['pasos_por_entorno']}", cnn_ppo),
        ("PPO", "λ de GAE", g(hp["lambda_gae"]), cnn_ppo),
        ("PPO", "escala de la recompensa", f"1/{hp['escala_recompensa']}", "prueba propia"),
        ("PPO", "pasos de entrenamiento", num(ppo["pasos"], 0), "piloto"),
        ("Todos", "descuento γ", g(hq["gamma"]), "valor habitual, no barrido"),
        ("Todos menos PPO", "ε inicial → final", f"1 → {g(hq['epsilon_min'])}", "valor habitual, no barrido"),
    ]
    guardar_tabla(pd.DataFrame(filas, columns=["Método", "Hiperparámetro", "Valor", "Origen"]), "T1_hiperparametros", "llrl")


def T2_final() -> None:
    """Métricas en filas y métodos en columnas. Baselines: un solo agente sin entrenar, por eso van sin ±."""
    metricas = (("Éxito (%)", "tasa_exito", 100, 1), ("Retorno", "retorno_media", 1, 0), ("Tiempo hasta meta (s)", "tiempo_meta_media", 1, 1),
                ("Velocidad media", "velocidad_media", 1, 1), ("Salidas de pista por episodio", "salidas_pista_media", 1, 2),
                ("Cambios de volante por s", "cambios_volante_por_s", 1, 2), ("Distancia al centro en rectas", "lateral_rectas", 1, 2))
    tabla = {"Métrica": [m[0] for m in metricas] + ["Q predicho − retorno real", "Pasos hasta el 50 % (miles)",
                                                    "Pasos de entrenamiento (miles)", "Minutos por entrenamiento"]}
    for nombre, ruta in BASELINES.items():
        r = leer_json(ruta)
        tabla[nombre] = [num(None if r.get(k) is None else f * r[k], dec) for _, k, f, dec in metricas] + ["—"] * 4
    for nombre, m in METODOS.items():
        rs = [leer_json(c / "test_resumen.json") for c in m["carpetas"]]
        costes = [leer_json(c / "coste.json") for c in m["carpetas"]]
        valores = [media_std([f * r[k] if r.get(k) is not None else None for r in rs], dec) for _, k, f, dec in metricas]
        semillas = pd.read_csv(m["carpetas"][0].parent / "test_semillas.csv")
        valores.append(media_std(semillas["sobreestimacion"], 0) if "sobreestimacion" in semillas else "—")
        umbral = [pasos_umbral(c) / 1000 for c in m["carpetas"]]
        assert not np.isnan(umbral).any(), f"{nombre}: alguna semilla no llega al umbral"
        valores += [media_std(umbral, 0), num(np.mean([c["pasos"] for c in costes]) / 1000, 0), num(np.mean([c["minutos"] for c in costes]), 0)]
        tabla[nombre] = valores
    guardar_tabla(pd.DataFrame(tabla), "T2_final", "l" + "r" * (len(tabla) - 1))


def T3_generalizacion() -> None:
    g = pd.read_csv(R / "generalizacion/tabla_generalizacion.csv")
    filas = [(r["metodo"], int(r["agentes"]), int(r["vueltas"]),
              num(r["exito_media_%"]) + ("" if pd.isna(r["exito_std_%"]) else f" ± {num(r['exito_std_%'])}"),
              num(r["pct_vuelta_media"]), num(r["tiempo_vuelta_s (solo completadas)"])) for _, r in g.iterrows()]
    guardar_tabla(pd.DataFrame(filas, columns=["Método", "Agentes", "Vueltas", "Vueltas completadas (%)", "Vuelta recorrida (%)",
                                               "Tiempo por vuelta completada (s)"]), "T3_generalizacion", "lrrrrr")


TODO = (F1_entorno, F2_barridos, F3_aprendizaje, F4_politica, F5_test, A1_sensibilidad, A2_sobreestimacion,
        A3_coche_parado, A4_recorte, T1_hiperparametros, T2_final, T3_generalizacion)


def main() -> None:
    pedidas = [a.upper() for a in sys.argv[1:]]
    desconocidas = set(pedidas) - {f.__name__.split("_")[0] for f in TODO}
    if desconocidas:
        sys.exit(f"No existe: {', '.join(sorted(desconocidas))}. Opciones: {', '.join(f.__name__.split('_')[0] for f in TODO)}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    for f in TODO:
        if not pedidas or f.__name__.split("_")[0] in pedidas:
            print(f"-> {f.__name__}")
            f()
    print(f"\nGuardado en {SALIDA}/")


if __name__ == "__main__":
    main()
