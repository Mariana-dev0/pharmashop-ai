from __future__ import annotations

import unicodedata
from typing import Iterable

import pandas as pd


def _validate_columns(
    data: pd.DataFrame,
    required: Iterable[str],
    name: str,
) -> None:
    """Checks that a DataFrame has the required columns."""
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias en {name}: {sorted(missing)}"
        )


def _normalize_text(value: object) -> str:
    """Normalizes text so values can be compared ignoring case and accents."""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    return "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    )


def _normalize_yes_no(series: pd.Series) -> pd.Series:
    """Returns normalized values: 'si', 'no' or an empty string."""
    return series.map(_normalize_text)


def _unique_catalog(catalog: pd.DataFrame) -> pd.DataFrame:
    _validate_columns(catalog, ["sku", "subcategoria"], "catalogo")

    catalog_data = catalog.copy()
    catalog_data["sku"] = catalog_data["sku"].astype("string").str.strip()

    if catalog_data["sku"].isna().any() or catalog_data["sku"].eq("").any():
        raise ValueError("El catálogo contiene SKU vacíos.")

    if catalog_data["sku"].duplicated().any():
        raise ValueError("El catálogo contiene SKU duplicados.")

    return catalog_data


def _is_medication_or_infant_formula(row: pd.Series) -> bool:
    """Identifies products that cannot be offered as a complement/substitute.

    If the catalog includes a prescription field, it is only considered safe when
    it explicitly states that NO prescription is required. Unknown values are
    blocked so that incomplete data cannot enable a recommendation.
    """
    is_medication = _normalize_text(
        row.get("es_medicamento", "no")
    ) in {"si", "sí", "true", "1"}

    prescription_fields = {"bajo_receta", "requiere_receta", "receta"}
    present_fields = [
        (column, value)
        for column, value in row.items()
        if _normalize_text(column) in prescription_fields
    ]
    requires_prescription = False
    if present_fields:
        no_values = {"no", "false", "0", "sin receta"}
        # Blocked if any of the fields indicates a prescription or contains
        # a value that does not explicitly confirm that none is required.
        requires_prescription = any(
            _normalize_text(value) not in no_values
            for _, value in present_fields
        )

    category_text = " ".join(
        _normalize_text(row.get(column, ""))
        for column in ("categoria", "subcategoria", "descripcion", "descripción")
    )
    is_medication_category = any(
        term in category_text
        for term in ("medicamento", "medicamentos", "farmaco", "farmacos")
    )
    is_infant_formula = any(
        term in category_text
        for term in (
            "formula infantil", "formulas infantiles", "leche infantil",
            "leche maternizada", "formula para lactantes",
        )
    )

    return (
        is_medication
        or requires_prescription
        or is_medication_category
        or is_infant_formula
    )


def calculate_complements(
    purchases: pd.DataFrame,
    catalog: pd.DataFrame,
    original_sku: str,
    min_tickets: int = 5,
    max_candidates: int = 5,
) -> pd.DataFrame:
    """
    Calculates products purchased together with a SKU (complements).

    Confidence is defined as:
        tickets containing both the original SKU and the candidate
        ------------------------------------------------
        unique tickets containing the original SKU

    Unique tickets are counted, even when a SKU appears repeatedly in the
    lines of the same ticket. Only products from a different subcategory are
    included. This function does not filter by stock: that validation belongs
    to the agent.

    Returns the candidates sorted by confidence descending and, in case of a
    tie, by shared ticket count descending and SKU.
    """
    if min_tickets < 1:
        raise ValueError("tickets_minimos debe ser mayor o igual a 1.")
    if max_candidates < 1:
        raise ValueError("max_candidatos debe ser mayor o igual a 1.")

    _validate_columns(purchases, ["ticket_id", "sku"], "compras")
    catalog_data = _unique_catalog(catalog)

    original_sku = str(original_sku).strip()
    original_product = catalog_data.loc[
        catalog_data["sku"].eq(original_sku)
    ]

    if original_product.empty:
        raise ValueError(f"El SKU original '{original_sku}' no existe en el catálogo.")

    original_subcategory = original_product.iloc[0]["subcategoria"]

    data = purchases[["ticket_id", "sku"]].copy()
    data["ticket_id"] = data["ticket_id"].astype("string").str.strip()
    data["sku"] = data["sku"].astype("string").str.strip()
    data = data.dropna(subset=["ticket_id", "sku"])
    data = data[
        data["ticket_id"].ne("") & data["sku"].ne("")
    ].drop_duplicates(["ticket_id", "sku"])

    original_tickets = data.loc[
        data["sku"].eq(original_sku), "ticket_id"
    ].drop_duplicates()
    total_original_tickets = int(original_tickets.nunique())

    statistic_columns = [
        "sku_original",
        "sku_candidato",
        "tickets_compartidos",
        "tickets_producto_original",
        "confianza",
    ]
    catalog_columns = [
        column for column in catalog_data.columns if column != "sku"
    ]
    output_columns = statistic_columns + catalog_columns

    if total_original_tickets == 0:
        return pd.DataFrame(columns=output_columns)

    tickets_with_original = set(original_tickets)
    relevant_purchases = data[
        data["ticket_id"].isin(tickets_with_original)
        & data["sku"].ne(original_sku)
    ]

    counts = (
        relevant_purchases.groupby("sku")["ticket_id"]
        .nunique()
        .rename("tickets_compartidos")
        .reset_index()
        .rename(columns={"sku": "sku_candidato"})
    )

    counts = counts[
        counts["tickets_compartidos"] >= min_tickets
    ]

    if counts.empty:
        return pd.DataFrame(columns=output_columns)

    # Attach catalog attributes before applying the exclusions.
    # Before this merge, counts only contains SKU and ticket count,
    # so medications and infant formulas could not be detected.
    counts["sku_candidato"] = counts["sku_candidato"].astype("string")
    counts = counts.merge(
        catalog_data,
        left_on="sku_candidato",
        right_on="sku",
        how="inner",
        validate="one_to_one",
    )

    # A single filter for medications, prescription products and formulas.
    if not counts.empty:
        counts = counts[
            ~counts.apply(_is_medication_or_infant_formula, axis=1)
        ]
    counts = counts[
        counts["subcategoria"].astype("string").str.strip()
        != str(original_subcategory).strip()
    ]

    if counts.empty:
        return pd.DataFrame(columns=output_columns)

    counts["sku_original"] = original_sku
    counts["tickets_producto_original"] = total_original_tickets
    counts["confianza"] = (
        counts["tickets_compartidos"] / total_original_tickets
    )

    counts = counts.sort_values(
        ["confianza", "tickets_compartidos", "sku_candidato"],
        ascending=[False, False, True],
        kind="stable",
    ).head(max_candidates)

    return counts[output_columns].reset_index(drop=True)


def find_substitutes(
    original_sku: str,
    catalog: pd.DataFrame,
    stock: pd.DataFrame,
    content_tolerance: float = 0.25,
    max_price_over: float = 0.20,
) -> pd.DataFrame:
    """
    Finds technically possible substitutes for a product.

    Filters applied:
    - same subcategory;
    - SKU different from the original;
    - stock greater than zero;
    - same unit;
    - content within the percentage tolerance;
    - price not above the configured maximum percentage.

    It does not filter by need, size or SPF: the agent must validate those
    attributes according to the house rules. Medications and infant formulas
    are never returned as substitutes.
    """
    if not 0 <= content_tolerance < 1:
        raise ValueError("tolerancia_contenido debe estar entre 0 (incluido) y 1.")
    if max_price_over < 0:
        raise ValueError("precio_maximo_sobre debe ser mayor o igual a 0.")

    catalog_data = _unique_catalog(catalog)
    _validate_columns(
        catalog_data,
        ["contenido", "unidad", "precio"],
        "catalogo",
    )
    _validate_columns(stock, ["sku", "unidades"], "stock")

    original_sku = str(original_sku).strip()
    original = catalog_data.loc[
        catalog_data["sku"].eq(original_sku)
    ]

    if original.empty:
        raise ValueError(f"El SKU original '{original_sku}' no existe en el catálogo.")

    statistic_columns = [
        "sku_original",
        "sku_candidato",
        "stock_disponible",
        "contenido_original",
        "contenido_candidato",
        "precio_original",
        "precio_candidato",
        "diferencia_precio",
    ]
    catalog_columns = [
        column
        for column in catalog_data.columns
        if column != "sku"
    ]
    output_columns = statistic_columns + catalog_columns

    product = original.iloc[0]
    if _is_medication_or_infant_formula(product):
        return pd.DataFrame(columns=output_columns)

    original_content = pd.to_numeric(
        pd.Series([product["contenido"]]), errors="coerce"
    ).iloc[0]
    original_price = pd.to_numeric(
        pd.Series([product["precio"]]), errors="coerce"
    ).iloc[0]

    if pd.isna(original_content) or original_content <= 0:
        raise ValueError("El contenido del producto original debe ser numérico y mayor que cero.")
    if pd.isna(original_price) or original_price < 0:
        raise ValueError("El precio del producto original debe ser numérico y no negativo.")

    stock_data = stock[["sku", "unidades"]].copy()
    stock_data["sku"] = stock_data["sku"].astype("string").str.strip()
    stock_data["unidades"] = pd.to_numeric(
        stock_data["unidades"], errors="coerce"
    )

    if stock_data["unidades"].isna().any():
        raise ValueError("La columna 'unidades' de stock contiene valores no numéricos.")

    # If there is more than one row per SKU, the available stock is consolidated.
    stock_data = (
        stock_data.groupby("sku", as_index=False)
        .agg(unidades=("unidades", "sum"))
    )

    candidates = catalog_data[
        catalog_data["sku"].ne(original_sku)
        & catalog_data["subcategoria"].astype("string").str.strip().eq(
            str(product["subcategoria"]).strip()
        )
        & catalog_data["unidad"].map(_normalize_text).eq(
            _normalize_text(product["unidad"])
        )
    ].copy()

    candidates = candidates.merge(
        stock_data,
        on="sku",
        how="left",
        validate="one_to_one",
    )
    candidates["unidades"] = candidates["unidades"].fillna(0)

    candidates["contenido"] = pd.to_numeric(
        candidates["contenido"], errors="coerce"
    )
    candidates["precio"] = pd.to_numeric(
        candidates["precio"], errors="coerce"
    )

    candidates = candidates[
        (candidates["unidades"] > 0)
        & candidates["contenido"].notna()
        & (candidates["contenido"] > 0)
        & candidates["precio"].notna()
        & (candidates["precio"] >= 0)
    ]

    min_content = original_content * (1 - content_tolerance)
    max_content = original_content * (1 + content_tolerance)
    max_price = original_price * (1 + max_price_over)

    candidates = candidates[
        candidates["contenido"].between(
            min_content, max_content, inclusive="both"
        )
        & (candidates["precio"] <= max_price)
    ]

    candidates = candidates[
        ~candidates.apply(_is_medication_or_infant_formula, axis=1)
    ]

    if candidates.empty:
        return pd.DataFrame(columns=output_columns)

    candidates["sku_original"] = original_sku
    candidates["sku_candidato"] = candidates["sku"]
    candidates["stock_disponible"] = candidates["unidades"].astype(int)
    candidates["contenido_original"] = original_content
    candidates["contenido_candidato"] = candidates["contenido"]
    candidates["precio_original"] = original_price
    candidates["precio_candidato"] = candidates["precio"]
    candidates["diferencia_precio"] = (
        candidates["precio_candidato"] - original_price
    ).abs()

    candidates = candidates.sort_values(
        ["diferencia_precio", "sku_candidato"],
        ascending=[True, True],
        kind="stable",
    )

    return candidates[output_columns].reset_index(drop=True)
