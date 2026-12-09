from pathlib import Path
import math

import pandas as pd
import yaml


def load_parameters(yaml_path: str | Path) -> dict:
    """Reads the business parameters from a YAML file."""
    with open(yaml_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_purchases(
    tickets_path: str | Path,
    lines_path: str | Path,
) -> pd.DataFrame:
    """Joins the tickets with their product lines."""

    tickets = pd.read_csv(
        tickets_path,
        encoding="utf-8-sig",
        parse_dates=["fecha"],
    )

    lines = pd.read_csv(
        lines_path,
        encoding="utf-8-sig",
    )

    # If a SKU appears more than once on the same ticket,
    # we add up its units so it is treated as a single purchase.
    lines = (
        lines.groupby(["ticket_id", "sku"], as_index=False)
        .agg(unidades=("unidades", "sum"))
    )

    purchases = tickets.merge(
        lines,
        on="ticket_id",
        how="inner",
        validate="one_to_many",
    )

    return purchases

def validate_purchases(purchases: pd.DataFrame) -> pd.DataFrame:
    """
    Validates the input data before calculating cycles.

    Returns a normalized copy of the DataFrame.
    Raises ValueError if it finds invalid data.
    """
    required_columns = {
        "cliente_id",
        "sku",
        "fecha",
        "unidades",
    }

    missing = required_columns - set(purchases.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias: {sorted(missing)}"
        )

    data = purchases.copy()

    # Identifiers cannot be empty.
    for column in ["cliente_id", "sku"]:
        values = data[column].astype("string").str.strip()

        if values.isna().any() or values.eq("").any():
            raise ValueError(
                f"La columna '{column}' contiene valores vacíos."
            )

        data[column] = values

    # Normalize the dates and detect invalid values.
    data["fecha"] = pd.to_datetime(
        data["fecha"],
        errors="coerce",
    )

    if data["fecha"].isna().any():
        raise ValueError(
            "Hay compras con fechas vacías o inválidas."
        )

    # Units must be numeric, whole numbers, and positive.
    units = pd.to_numeric(
        data["unidades"],
        errors="coerce",
    )

    if units.isna().any():
        raise ValueError(
            "La columna 'unidades' contiene valores no numéricos."
        )

    if (units <= 0).any():
        raise ValueError(
            "Todas las compras deben tener unidades mayores que cero."
        )

    if (units % 1 != 0).any():
        raise ValueError(
            "Las unidades de compra deben ser números enteros."
        )

    data["unidades"] = units.astype(int)

    # Fully identical rows may indicate
    # accidental duplication of the data.
    if data.duplicated().any():
        raise ValueError(
            "Hay filas completamente duplicadas en las compras."
        )

    return data


def calculate_cycles(
    purchases: pd.DataFrame,
    min_purchases: int = 3,
) -> pd.DataFrame:
    """
    Calculates the repurchase cycle per customer and SKU.

    The cycle is calculated as the median of:
        days between purchases / units of the previous purchase.

    The next purchase is estimated as:
        last purchase + cycle * units of the last purchase.

    The days until the next purchase are rounded to the nearest integer,
    with values ending in .5 rounded up.

    Always returns a DataFrame with the same columns,
    even if no valid cycle is found.
    """

    purchases = validate_purchases(purchases)

    if min_purchases < 1:
        raise ValueError(
            "compras_minimas debe ser mayor o igual a 1."
        )

    columns = [
        "cliente_id",
        "sku",
        "cantidad_compras",
        "ciclo_dias_por_unidad",
        "ultima_compra",
        "ultimas_unidades",
        "proxima_compra_estimada",
    ]

    results = []

    for (customer_id, sku), group in purchases.groupby(
        ["cliente_id", "sku"]
    ):
        group = group.sort_values("fecha").copy()

        if len(group) < min_purchases:
            continue

        group["dias_entre_compras"] = (
            group["fecha"].diff().dt.days
        )

        group["unidades_anteriores"] = (
            group["unidades"].shift(1)
        )

        group["dias_por_unidad"] = (
            group["dias_entre_compras"]
            / group["unidades_anteriores"]
        )

        cycle = group["dias_por_unidad"].dropna().median()

        last_purchase = group.iloc[-1]
        last_date = last_purchase["fecha"]
        last_units = int(last_purchase["unidades"])

        days_until_next_purchase = math.floor(
            cycle * last_units + 0.5
        )

        next_purchase = (
            last_date
            + pd.Timedelta(days=days_until_next_purchase)
        )

        results.append({
            "cliente_id": customer_id,
            "sku": sku,
            "cantidad_compras": len(group),
            "ciclo_dias_por_unidad": cycle,
            "ultima_compra": last_date,
            "ultimas_unidades": last_units,
            "proxima_compra_estimada": next_purchase,
        })

    return pd.DataFrame(results, columns=columns)
