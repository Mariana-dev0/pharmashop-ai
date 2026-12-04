from pathlib import Path
import math

import pandas as pd
import yaml


def cargar_parametros(ruta_yaml: str | Path) -> dict:
    """Lee los parámetros de negocio desde un archivo YAML."""
    with open(ruta_yaml, "r", encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)


def cargar_compras(
    ruta_tickets: str | Path,
    ruta_lineas: str | Path,
) -> pd.DataFrame:
    """Une los tickets con sus líneas de productos."""

    tickets = pd.read_csv(
        ruta_tickets,
        encoding="utf-8-sig",
        parse_dates=["fecha"],
    )

    lineas = pd.read_csv(
        ruta_lineas,
        encoding="utf-8-sig",
    )

    # Si un SKU aparece más de una vez en el mismo ticket,
    # sumamos sus unidades para tratarlo como una compra.
    lineas = (
        lineas.groupby(["ticket_id", "sku"], as_index=False)
        .agg(unidades=("unidades", "sum"))
    )

    compras = tickets.merge(
        lineas,
        on="ticket_id",
        how="inner",
        validate="one_to_many",
    )

    return compras

def validar_compras(compras: pd.DataFrame) -> pd.DataFrame:
    """
    Valida los datos de entrada antes de calcular ciclos.

    Devuelve una copia normalizada del DataFrame.
    Lanza ValueError si encuentra datos inválidos.
    """
    columnas_requeridas = {
        "cliente_id",
        "sku",
        "fecha",
        "unidades",
    }

    faltantes = columnas_requeridas - set(compras.columns)

    if faltantes:
        raise ValueError(
            f"Faltan columnas obligatorias: {sorted(faltantes)}"
        )

    datos = compras.copy()

    # Los identificadores no pueden estar vacíos.
    for columna in ["cliente_id", "sku"]:
        valores = datos[columna].astype("string").str.strip()

        if valores.isna().any() or valores.eq("").any():
            raise ValueError(
                f"La columna '{columna}' contiene valores vacíos."
            )

        datos[columna] = valores

    # Normalizar las fechas y detectar valores inválidos.
    datos["fecha"] = pd.to_datetime(
        datos["fecha"],
        errors="coerce",
    )

    if datos["fecha"].isna().any():
        raise ValueError(
            "Hay compras con fechas vacías o inválidas."
        )

    # Las unidades deben ser numéricas, enteras y positivas.
    unidades = pd.to_numeric(
        datos["unidades"],
        errors="coerce",
    )

    if unidades.isna().any():
        raise ValueError(
            "La columna 'unidades' contiene valores no numéricos."
        )

    if (unidades <= 0).any():
        raise ValueError(
            "Todas las compras deben tener unidades mayores que cero."
        )

    if (unidades % 1 != 0).any():
        raise ValueError(
            "Las unidades de compra deben ser números enteros."
        )

    datos["unidades"] = unidades.astype(int)

    # Las filas completamente idénticas pueden indicar
    # una duplicación accidental de los datos.
    if datos.duplicated().any():
        raise ValueError(
            "Hay filas completamente duplicadas en las compras."
        )

    return datos


def calcular_ciclos(
    compras: pd.DataFrame,
    compras_minimas: int = 3,
) -> pd.DataFrame:
    """
    Calcula el ciclo de recompra por cliente y SKU.

    El ciclo se calcula como la mediana de:
        días entre compras / unidades de la compra anterior.

    La próxima compra se estima como:
        última compra + ciclo * unidades de la última compra.

    Los días hasta la próxima compra se redondean al entero más cercano,
    con los valores terminados en .5 redondeados hacia arriba.

    Devuelve siempre un DataFrame con las mismas columnas,
    aunque no se encuentre ningún ciclo válido.
    """

    compras = validar_compras(compras)

    if compras_minimas < 1:
        raise ValueError(
            "compras_minimas debe ser mayor o igual a 1."
        )

    columnas = [
        "cliente_id",
        "sku",
        "cantidad_compras",
        "ciclo_dias_por_unidad",
        "ultima_compra",
        "ultimas_unidades",
        "proxima_compra_estimada",
    ]

    resultados = []

    for (cliente_id, sku), grupo in compras.groupby(
        ["cliente_id", "sku"]
    ):
        grupo = grupo.sort_values("fecha").copy()

        if len(grupo) < compras_minimas:
            continue

        grupo["dias_entre_compras"] = (
            grupo["fecha"].diff().dt.days
        )

        grupo["unidades_anteriores"] = (
            grupo["unidades"].shift(1)
        )

        grupo["dias_por_unidad"] = (
            grupo["dias_entre_compras"]
            / grupo["unidades_anteriores"]
        )

        ciclo = grupo["dias_por_unidad"].dropna().median()

        ultima_compra = grupo.iloc[-1]
        ultima_fecha = ultima_compra["fecha"]
        ultimas_unidades = int(ultima_compra["unidades"])

        dias_hasta_proxima_compra = math.floor(
            ciclo * ultimas_unidades + 0.5
        )

        proxima_compra = (
            ultima_fecha
            + pd.Timedelta(days=dias_hasta_proxima_compra)
        )

        resultados.append({
            "cliente_id": cliente_id,
            "sku": sku,
            "cantidad_compras": len(grupo),
            "ciclo_dias_por_unidad": ciclo,
            "ultima_compra": ultima_fecha,
            "ultimas_unidades": ultimas_unidades,
            "proxima_compra_estimada": proxima_compra,
        })

    return pd.DataFrame(resultados, columns=columnas)



