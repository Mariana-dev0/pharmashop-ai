import pandas as pd
import pytest

from src.contactos.candidatos import calculate_complements, find_substitutes


@pytest.fixture
def catalog():
    rows = [
        # sku, description (descripcion), category (categoria), subcategory (subcategoria), content, unit, price, is_medication (es_medicamento)
        ("S1001", "Shampoo original", "Higiene", "Shampoo", 400, "ml", 1000, "no"),
        ("S1002", "Otro shampoo", "Higiene", "Shampoo", 400, "ml", 950, "no"),
        ("S1003", "Acondicionador", "Higiene", "Acondicionador", 350, "ml", 900, "no"),
        ("S1004", "Acondicionador caro", "Higiene", "Acondicionador", 500, "ml", 1200, "no"),
        ("S1005", "Sin stock", "Higiene", "Acondicionador", 400, "ml", 1000, "no"),
        ("S1006", "Contenido fuera de rango", "Higiene", "Acondicionador", 600, "ml", 1000, "no"),
        ("S1007", "Otra unidad", "Higiene", "Acondicionador", 400, "g", 1000, "no"),
        ("S1008", "Medicamento", "Medicamentos", "Acondicionador", 400, "ml", 900, "si"),
        ("S1009", "Fórmula infantil", "Alimentación", "Fórmulas infantiles", 400, "g", 900, "no"),
        ("S1010", "Jabón líquido", "Higiene", "Jabón líquido", 300, "ml", 700, "no"),
    ]
    columns = [
        "sku", "descripcion", "categoria", "subcategoria", "contenido",
        "unidad", "precio", "es_medicamento",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df["marca"] = "Marca"
    df["necesidad"] = "uso general"
    df["fragancia"] = "no"
    df["talle"] = ""
    df["etapa"] = ""
    df["fps"] = ""
    df["bajo_receta"] = "no"
    return df


@pytest.fixture
def catalog_substitutes(catalog):
    """Prepares alternatives from the same subcategory as the original product."""
    data = catalog.copy()
    same_subcategory_skus = ["S1003", "S1004", "S1005", "S1006", "S1007", "S1008"]
    data.loc[
        data["sku"].isin(same_subcategory_skus), "subcategoria"
    ] = "Shampoo"
    # This shampoo falls outside the content limits.
    data.loc[data["sku"] == "S1002", "contenido"] = 600
    return data


@pytest.fixture
def stock():
    return pd.DataFrame({
        "sku": ["S1001", "S1002", "S1003", "S1004", "S1005",
                "S1006", "S1007", "S1008", "S1009"],
        "unidades": [10, 10, 8, 5, 0, 10, 10, 10, 10],
    })


def test_complements_calculates_confidence_and_requires_minimum(catalog):
    purchases = pd.DataFrame({
        "ticket_id": ["T1", "T2", "T3", "T4", "T5", "T6",
                      "T1", "T2", "T3", "T4", "T5"],
        "sku": ["S1001"] * 6 + ["S1010"] * 5,
    })
    result = calculate_complements(purchases, catalog, "S1001")
    assert len(result) == 1
    row = result.iloc[0]
    assert row["sku_candidato"] == "S1010"
    assert row["tickets_compartidos"] == 5
    assert row["tickets_producto_original"] == 6
    assert row["confianza"] == pytest.approx(5 / 6)


def test_complements_counts_unique_ticket_even_with_repeated_lines(catalog):
    purchases = pd.DataFrame({
        "ticket_id": ["T1", "T1", "T1", "T1", "T2", "T3", "T4", "T5"],
        "sku": ["S1001", "S1001", "S1010", "S1010",
                "S1001", "S1001", "S1001", "S1001"],
    })
    result = calculate_complements(
        purchases, catalog, "S1001", min_tickets=1
    )
    row = result.loc[result["sku_candidato"] == "S1010"].iloc[0]
    assert row["tickets_compartidos"] == 1
    assert row["tickets_producto_original"] == 5
    assert row["confianza"] == pytest.approx(0.2)


def test_complements_excludes_same_subcategory(catalog):
    purchases = pd.DataFrame({
        "ticket_id": [f"T{i}" for i in range(1, 7)] * 2,
        "sku": ["S1001"] * 6 + ["S1002"] * 6,
    })
    result = calculate_complements(
        purchases, catalog, "S1001", min_tickets=5
    )
    assert "S1002" not in result["sku_candidato"].tolist()


def test_complements_sorts_by_confidence_and_respects_maximum(catalog):
    tickets = [f"T{i}" for i in range(1, 11)]
    rows = [{"ticket_id": t, "sku": "S1001"} for t in tickets]
    for sku, quantity in [("S1010", 9), ("S1003", 8), ("S1004", 7),
                          ("S1005", 6), ("S1006", 5), ("S1007", 4)]:
        rows += [{"ticket_id": t, "sku": sku} for t in tickets[:quantity]]
    result = calculate_complements(
        pd.DataFrame(rows), catalog, "S1001",
        min_tickets=1, max_candidates=3,
    )
    assert result["sku_candidato"].tolist() == ["S1010", "S1003", "S1004"]
    assert result["confianza"].tolist() == pytest.approx([0.9, 0.8, 0.7])


def test_complements_empty_if_no_original_tickets(catalog):
    purchases = pd.DataFrame({"ticket_id": ["T1"], "sku": ["S1010"]})
    result = calculate_complements(purchases, catalog, "S1001")
    assert result.empty
    assert "sku_candidato" in result.columns


def test_complements_rejects_nonexistent_original_sku(catalog):
    purchases = pd.DataFrame({"ticket_id": ["T1"], "sku": ["S1001"]})
    with pytest.raises(ValueError, match="no existe en el catálogo"):
        calculate_complements(purchases, catalog, "S9999")


@pytest.mark.parametrize("kwargs, message", [
    ({"min_tickets": 0}, "tickets_minimos"),
    ({"max_candidates": 0}, "max_candidatos"),
])
def test_complements_rejects_invalid_parameters(catalog, kwargs, message):
    purchases = pd.DataFrame({"ticket_id": ["T1"], "sku": ["S1001"]})
    with pytest.raises(ValueError, match=message):
        calculate_complements(purchases, catalog, "S1001", **kwargs)


def test_substitutes_applies_filters_and_sorts_by_price_difference(catalog_substitutes, stock):
    result = find_substitutes("S1001", catalog_substitutes, stock)
    assert result["sku_candidato"].tolist() == ["S1003", "S1004"]
    assert result.iloc[0]["stock_disponible"] == 8
    assert result.iloc[0]["diferencia_precio"] == pytest.approx(100)


def test_substitutes_includes_content_and_price_limits(catalog_substitutes, stock):
    catalog_substitutes.loc[catalog_substitutes["sku"] == "S1003", "contenido"] = 300
    catalog_substitutes.loc[catalog_substitutes["sku"] == "S1003", "precio"] = 1200
    result = find_substitutes("S1001", catalog_substitutes, stock)
    assert "S1003" in result["sku_candidato"].tolist()


def test_substitutes_excludes_no_stock_out_of_range_and_other_unit(catalog_substitutes, stock):
    result = find_substitutes("S1001", catalog_substitutes, stock)
    skus = result["sku_candidato"].tolist()
    assert "S1005" not in skus
    assert "S1006" not in skus
    assert "S1007" not in skus


def test_substitutes_excludes_medications_and_infant_formula(catalog_substitutes, stock):
    result = find_substitutes("S1001", catalog_substitutes, stock)
    assert "S1008" not in result["sku_candidato"].tolist()
    assert "S1009" not in result["sku_candidato"].tolist()


@pytest.mark.parametrize("sku", ["S1008", "S1009"])
def test_does_not_search_substitutes_for_medication_or_formula(catalog_substitutes, stock, sku):
    assert find_substitutes(sku, catalog_substitutes, stock).empty


def test_substitutes_empty_if_no_stock(catalog_substitutes, stock):
    stock["unidades"] = 0
    result = find_substitutes("S1001", catalog_substitutes, stock)
    assert result.empty
    assert "sku_candidato" in result.columns


def test_substitutes_rejects_nonexistent_original_sku(catalog_substitutes, stock):
    with pytest.raises(ValueError, match="no existe en el catálogo"):
        find_substitutes("S9999", catalog_substitutes, stock)


@pytest.mark.parametrize("kwargs, message", [
    ({"content_tolerance": -0.1}, "tolerancia_contenido"),
    ({"content_tolerance": 1}, "tolerancia_contenido"),
    ({"max_price_over": -0.1}, "precio_maximo_sobre"),
])
def test_substitutes_rejects_invalid_parameters(catalog_substitutes, stock, kwargs, message):
    with pytest.raises(ValueError, match=message):
        find_substitutes("S1001", catalog_substitutes, stock, **kwargs)
