"""Evaluación (test) común a TODOS los agentes: aleatorio, heurístico, Q-learning, DQN y PPO.

Todos se evalúan exactamente igual: los mismos episodios, con las mismas semillas de test (y por tanto
las mismas salidas), sin explorar y sin aprender. Así la comparación es justa.

Uso:
    from src.evaluacion import evaluar, resumir, guardar
    filas = evaluar(env, agente.elegir_accion, episodios=100, semilla_inicial=10000)
    resumen = resumir(filas)
    guardar(filas, resumen, "results/baselines", "heuristico")
"""
import json
import os
import shutil

import numpy as np
import pandas as pd

from src.envs.tramo_wrapper import FPS

ACCION_DERECHA, ACCION_IZQUIERDA = 1, 2   # acciones discretas de CarRacing: 0 nada, 1 dcha, 2 izda, 3 gas, 4 freno
CURVATURA_RECTA = 0.15                    # |giro de la pista en las próximas casillas| < 0,15 rad (~9°) = recta


def evaluar(env, politica, episodios: int = 100, semilla_inicial: int = 10_000, al_paso=None) -> list[dict]:
    """Juega 'episodios' episodios con la política (función observación -> acción).

    El episodio i usa la semilla semilla_inicial + i, que fija la variación de la salida del coche.
    Devuelve una fila (diccionario) por episodio con lo ocurrido.
    al_paso: función opcional al_paso(episodio, recompensa, fin) llamada tras cada paso. La usa DQN para
    medir la sobreestimación (comparar el Q que predice con el retorno que obtiene de verdad).
    """
    filas = []
    for i in range(episodios):
        semilla = semilla_inicial + i
        obs, info = env.reset(seed=semilla)
        suma_velocidad, terminado = 0.0, False
        ultimo_giro, cambios_volante, laterales_recta = None, 0, []
        while not terminado:
            accion = int(politica(obs))
            # Suavidad: cambios de volante izquierda <-> derecha (aunque haya acciones sin girar en medio)
            if accion in (ACCION_DERECHA, ACCION_IZQUIERDA):
                if ultimo_giro is not None and accion != ultimo_giro:
                    cambios_volante += 1
                ultimo_giro = accion
            # Posición lateral cuando la pista que viene es recta (las características se calculan igual
            # sea cual sea la observación del agente, así vale también para los agentes con imagen)
            lateral, _, _, curvatura = env._caracteristicas()
            if abs(curvatura) < CURVATURA_RECTA:
                laterales_recta.append(lateral)
            obs, recompensa, terminated, truncated, info = env.step(accion)
            suma_velocidad += info["velocidad"]
            terminado = terminated or truncated
            if al_paso is not None:
                al_paso(i, recompensa, terminado)
        filas.append({
            "episodio": i,
            "semilla": semilla,
            "retorno": info["retorno"],
            "motivo_fin": info["motivo_fin"],
            "llega_meta": info["llega_meta"],
            "tiempo_s": info["tiempo_s"],
            "pasos": info["pasos"],
            "casillas_pisadas": info["casillas_pisadas"],
            "salidas_pista": info["salidas_pista"],
            "tiempo_fuera_s": info["frames_fuera_total"] / FPS,
            "velocidad_media": suma_velocidad / info["pasos"],
            "cambios_volante_por_s": cambios_volante / info["tiempo_s"],
            # distancia típica al centro en las rectas (raíz de la media de lateral^2), en semianchos
            "lateral_rectas": float(np.sqrt(np.mean(np.square(laterales_recta)))) if laterales_recta else np.nan,
        })
    return filas


def elegir_mejor(historial: pd.DataFrame, ventana: int = 5) -> dict:
    """Elige el MEJOR modelo de un entrenamiento: el que acaba la racha de 'ventana' tests en línea seguidos
    con mayor éxito medio (si empatan, la de mayor retorno medio; si siguen empatados, la primera).

    El test en línea usa las semillas de VALIDACIÓN, nunca las del test final: elegir así no es hacer trampa.
    Devuelve la fila del historial en la que está ese modelo y sus medias.
    """
    test = historial.dropna(subset=["test_exito"])
    medias = test[["test_exito", "test_retorno"]].rolling(ventana).mean().dropna().round(6)
    if medias.empty:
        raise ValueError(f"Hacen falta al menos {ventana} tests en línea para elegir el mejor modelo.")
    fila = medias.sort_values(["test_exito", "test_retorno"], ascending=False, kind="stable").index[0]
    return {"episodio": int(historial.loc[fila, "episodio"]), "ventana_tests": ventana,
            "exito_medio": float(medias.loc[fila, "test_exito"]),
            "retorno_medio": float(medias.loc[fila, "test_retorno"])}


def guardar_mejor(historial: pd.DataFrame, carpeta: str, extension: str) -> None:
    """Copia el mejor de los modelos de <carpeta>/intermedios/ a modelo_mejor y apunta cuál es en mejor.json."""
    mejor = elegir_mejor(historial)
    ep = historial["episodio"] == mejor["episodio"]
    mejor["paso"] = int(historial.loc[ep, "paso"].iloc[0] if "paso" in historial
                        else historial.loc[historial["episodio"] <= mejor["episodio"], "pasos"].sum())
    shutil.copy(os.path.join(carpeta, "intermedios", f"ep{mejor['episodio']}{extension}"),
                os.path.join(carpeta, f"modelo_mejor{extension}"))
    with open(os.path.join(carpeta, "mejor.json"), "w", encoding="utf-8") as f:
        json.dump(mejor, f, indent=2)
    print(f"Mejor modelo: episodio {mejor['episodio']} (paso {mejor['paso']}), éxito medio "
          f"{mejor['exito_medio']:.0%} en {mejor['ventana_tests']} tests en línea -> modelo_mejor{extension}")


def resumir(filas: list[dict]) -> dict:
    """Métricas de la tabla final a partir de las filas de evaluar()."""
    df = pd.DataFrame(filas)
    exitos = df[df["llega_meta"]]
    resumen = {
        "episodios": len(df),
        "retorno_media": float(df["retorno"].mean()),
        "retorno_std": float(df["retorno"].std(ddof=0)),
        "tasa_exito": float(df["llega_meta"].mean()),
        # el tiempo hasta la meta solo tiene sentido en los episodios que llegan
        "tiempo_meta_media": float(exitos["tiempo_s"].mean()) if len(exitos) else None,
        "tiempo_meta_std": float(exitos["tiempo_s"].std(ddof=0)) if len(exitos) else None,
        "casillas_media": float(df["casillas_pisadas"].mean()),
        "salidas_pista_media": float(df["salidas_pista"].mean()),
        "velocidad_media": float(df["velocidad_media"].mean()),
        "cambios_volante_por_s": float(df["cambios_volante_por_s"].mean()),
        "lateral_rectas": float(df["lateral_rectas"].mean()),
        "motivos_fin": {k: int(v) for k, v in df["motivo_fin"].value_counts().items()},
    }
    return resumen


METRICAS_SEMILLAS = ("retorno_media", "tasa_exito", "tiempo_meta_media", "casillas_media",
                     "salidas_pista_media", "velocidad_media", "cambios_volante_por_s", "lateral_rectas")


def resumir_semillas(resumenes: list[dict], metricas=METRICAS_SEMILLAS) -> dict:
    """Resultado del MÉTODO a partir de los resúmenes de varios agentes (uno por semilla de entrenamiento).

    Cada métrica se da como media y desviación ENTRE semillas (ddof=0, como el resto): la desviación
    mide cuánto depende el resultado de la suerte del entrenamiento. Es la fila de la tabla final.
    """
    resumen = {"semillas": len(resumenes)}
    for m in metricas:
        valores = [r[m] for r in resumenes if r.get(m) is not None and not np.isnan(r[m])]
        resumen[f"{m}_media"] = float(np.mean(valores)) if valores else None
        resumen[f"{m}_std"] = float(np.std(valores)) if valores else None
    return resumen


def nombre_cpu() -> str:
    """Nombre del procesador (en Windows, platform.processor() solo da un código)."""
    try:
        import winreg
        clave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(clave, "ProcessorNameString")[0].strip()
    except OSError:
        import platform
        return platform.processor()


def guardar_resumen_metodo(metodo: str, carpetas: list[str], resumenes: list[dict], nombre_salida: str,
                           metricas_extra: tuple = ()) -> dict:
    """Junta el test de varios agentes del mismo método (uno por semilla de entrenamiento).

    Guarda en la carpeta que contiene a todas:
        <nombre_salida>_semillas.csv           una fila por semilla (métricas + coste de entrenamiento)
        <nombre_salida>_resumen_semillas.json  media ± desviación ENTRE semillas, coste y hardware
    y lo imprime. Cada resumen debe llevar 'semilla_entrenamiento'. El coste se lee de coste.json.
    """
    destino = os.path.commonpath([os.path.abspath(c) for c in carpetas])
    filas, costes = [], []
    for c, r in zip(carpetas, resumenes):
        ruta = os.path.join(c, "coste.json")
        cst = json.load(open(ruta, encoding="utf-8")) if os.path.exists(ruta) else {}
        costes.append(cst)
        filas.append({"carpeta": os.path.basename(c), **{k: v for k, v in r.items() if k != "motivos_fin"},
                      "minutos_entrenamiento": cst.get("minutos"), "pasos_entrenamiento": cst.get("pasos")})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(destino, f"{nombre_salida}_semillas.csv"), index=False)

    resumen = {"metodo": metodo, **resumir_semillas(resumenes, METRICAS_SEMILLAS + tuple(metricas_extra))}
    resumen["episodios_por_semilla"] = resumenes[0]["episodios"]
    resumen["tasa_exito_todos_los_episodios"] = float((tabla["tasa_exito"] * tabla["episodios"]).sum()
                                                      / tabla["episodios"].sum())
    resumen["minutos_entrenamiento_media"] = float(tabla["minutos_entrenamiento"].mean())
    resumen["pasos_entrenamiento_media"] = float(tabla["pasos_entrenamiento"].mean())
    gpu = costes[0].get("gpu")
    resumen["hardware"] = (f"{nombre_cpu()} ({os.cpu_count()} hilos)"
                           + (f" + GPU {gpu}" if gpu else ", 1 núcleo por entrenamiento, sin GPU"))
    with open(os.path.join(destino, f"{nombre_salida}_resumen_semillas.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    r = resumen
    tiempo = (f"{r['tiempo_meta_media_media']:.2f} ± {r['tiempo_meta_media_std']:.2f} s"
              if r["tiempo_meta_media_media"] is not None else "-")
    print(f"\n=== {metodo}: {r['semillas']} semillas de entrenamiento x {r['episodios_por_semilla']} episodios "
          f"de {nombre_salida} (media ± desviación ENTRE semillas) ===")
    print(f"éxito {r['tasa_exito_media']:.1%} ± {r['tasa_exito_std']:.1%} | "
          f"retorno {r['retorno_media_media']:.1f} ± {r['retorno_media_std']:.1f} | tiempo a meta {tiempo} | "
          f"vel. media {r['velocidad_media_media']:.1f} | salidas {r['salidas_pista_media_media']:.2f}")
    print(f"suavidad: {r['cambios_volante_por_s_media']:.2f} ± {r['cambios_volante_por_s_std']:.2f} cambios de "
          f"volante/s, {r['lateral_rectas_media']:.2f} semianchos del centro en rectas")
    for m in metricas_extra:
        if r[f"{m}_media"] is not None:
            print(f"{m}: {r[f'{m}_media']:.1f} ± {r[f'{m}_std']:.1f}")
    print(f"coste: {r['minutos_entrenamiento_media']:.1f} min y {r['pasos_entrenamiento_media']:.0f} pasos "
          f"por entrenamiento ({r['hardware']})")
    print(f"\nGuardado en {destino}/{nombre_salida}_semillas.csv y {nombre_salida}_resumen_semillas.json")
    return resumen


def guardar(filas: list[dict], resumen: dict, carpeta: str, nombre: str) -> None:
    """Datos crudos (un CSV con una fila por episodio) y resumen (JSON)."""
    os.makedirs(carpeta, exist_ok=True)
    pd.DataFrame(filas).to_csv(os.path.join(carpeta, f"{nombre}_episodios.csv"), index=False)
    with open(os.path.join(carpeta, f"{nombre}_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)


def imprimir(nombre: str, resumen: dict) -> None:
    r = resumen
    tiempo = (f"{r['tiempo_meta_media']:5.2f} ± {r['tiempo_meta_std']:4.2f} s"
              if r["tiempo_meta_media"] is not None else "      -       ")
    print(f"{nombre:12s} | retorno {r['retorno_media']:8.1f} ± {r['retorno_std']:6.1f} | "
          f"éxito {r['tasa_exito']:6.1%} | tiempo a meta {tiempo} | casillas {r['casillas_media']:5.1f} | "
          f"salidas {r['salidas_pista_media']:4.2f} | vel. media {r['velocidad_media']:5.1f}")
    print(f"{'':12s}   suavidad: {r['cambios_volante_por_s']:.2f} cambios de volante/s, "
          f"{r['lateral_rectas']:.2f} semianchos del centro en rectas")
    print(f"{'':12s}   motivos de fin: {r['motivos_fin']}")
