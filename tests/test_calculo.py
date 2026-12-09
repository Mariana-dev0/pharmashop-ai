import pandas as pd
import pytest

from src.contactos.calculo import calculate_cycles


@pytest.fixture
def basic_purchases():
    """Purchases from one customer that allow a known cycle to be calculated."""
    return pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
            "2026-01-31",
        ]),
        "unidades": [2, 2, 4],
    })


def test_does_not_calculate_cycle_with_fewer_than_three_purchases():
    """A customer-product pair with only two purchases does not generate a cycle."""
    purchases = pd.DataFrame({
        "cliente_id": ["C001", "C001"],
        "sku": ["S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
        ]),
        "unidades": [2, 2],
    })

    result = calculate_cycles(purchases, min_purchases=3)

    assert result.empty


def test_calculates_cycle_with_three_purchases(basic_purchases):
    """Checks the cycle calculation and the estimated next date."""
    result = calculate_cycles(basic_purchases, min_purchases=3)

    assert len(result) == 1

    cycle = result.iloc[0]

    # Interval 1: 10 days / 2 units = 5 days per unit.
    # Interval 2: 20 days / 2 units = 10 days per unit.
    # Median: (5 + 10) / 2 = 7.5.
    assert cycle["ciclo_dias_por_unidad"] == pytest.approx(7.5)

    # Last purchase: 2026-01-31, with 4 units.
    # 7.5 * 4 = 30 days.
    assert cycle["ultima_compra"] == pd.Timestamp("2026-01-31")
    assert cycle["ultimas_unidades"] == 4
    assert cycle["proxima_compra_estimada"] == pd.Timestamp("2026-03-02")


def test_rounds_half_day_up():
    """A result of 1.5 days is rounded up to 2 days."""
    purchases = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
        ]),
        "unidades": [2, 2, 3],
    })

    result = calculate_cycles(purchases, min_purchases=3)

    cycle = result.iloc[0]

    # Both intervals: 1 day / 2 units = 0.5.
    # Cycle: 0.5 days per unit.
    # Next date: 0.5 * 3 = 1.5 days, rounded to 2.
    assert cycle["ciclo_dias_por_unidad"] == pytest.approx(0.5)
    assert cycle["proxima_compra_estimada"] == pd.Timestamp("2026-01-05")


def test_calculates_each_customer_product_separately():
    """Does not mix purchases of different customers or products."""
    purchases = pd.DataFrame({
        "cliente_id": [
            "C001", "C001", "C001",
            "C002", "C002", "C002",
        ],
        "sku": [
            "S001", "S001", "S001",
            "S001", "S001", "S001",
        ],
        "fecha": pd.to_datetime([
            "2026-01-01", "2026-01-11", "2026-01-21",
            "2026-01-01", "2026-01-21", "2026-02-10",
        ]),
        "unidades": [1, 1, 1, 2, 2, 2],
    })

    result = calculate_cycles(purchases, min_purchases=3)

    assert len(result) == 2
    assert set(result["cliente_id"]) == {"C001", "C002"}

    cycles = result.set_index("cliente_id")["ciclo_dias_por_unidad"]

    assert cycles["C001"] == pytest.approx(10)
    assert cycles["C002"] == pytest.approx(10)


def test_input_order_does_not_change_result(basic_purchases):
    """The function sorts the purchases by date before calculating."""
    sorted_result = calculate_cycles(basic_purchases, min_purchases=3)

    shuffled_result = calculate_cycles(
        basic_purchases.sample(frac=1, random_state=42),
        min_purchases=3,
    )

    columns = [
        "cliente_id",
        "sku",
        "ciclo_dias_por_unidad",
        "ultima_compra",
        "ultimas_unidades",
        "proxima_compra_estimada",
    ]

    pd.testing.assert_frame_equal(
        sorted_result[columns].reset_index(drop=True),
        shuffled_result[columns].reset_index(drop=True),
    )


def test_returns_empty_result_if_no_purchases():
    """A DataFrame without purchases must not cause an error."""
    purchases = pd.DataFrame({
        "cliente_id": pd.Series(dtype="str"),
        "sku": pd.Series(dtype="str"),
        "fecha": pd.Series(dtype="datetime64[ns]"),
        "unidades": pd.Series(dtype="int"),
    })

    result = calculate_cycles(purchases, min_purchases=3)

    assert result.empty

def test_empty_result_keeps_expected_columns():
    """An empty result must keep the output schema."""
    purchases = pd.DataFrame({
        "cliente_id": pd.Series(dtype="str"),
        "sku": pd.Series(dtype="str"),
        "fecha": pd.Series(dtype="datetime64[ns]"),
        "unidades": pd.Series(dtype="int"),
    })

    result = calculate_cycles(purchases, min_purchases=3)

    expected_columns = [
        "cliente_id",
        "sku",
        "cantidad_compras",
        "ciclo_dias_por_unidad",
        "ultima_compra",
        "ultimas_unidades",
        "proxima_compra_estimada",
    ]

    assert result.empty
    assert result.columns.tolist() == expected_columns

def test_rejects_zero_units():
    purchases = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
            "2026-01-21",
        ]),
        "unidades": [2, 0, 2],
    })

    with pytest.raises(ValueError, match="mayores que cero"):
        calculate_cycles(purchases)


def test_rejects_negative_units():
    purchases = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
            "2026-01-21",
        ]),
        "unidades": [2, -1, 2],
    })

    with pytest.raises(ValueError, match="mayores que cero"):
        calculate_cycles(purchases)


def test_rejects_non_numeric_units():
    purchases = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
            "2026-01-21",
        ]),
        "unidades": [2, "desconocido", 2],
    })

    with pytest.raises(ValueError, match="no numéricos"):
        calculate_cycles(purchases)


def test_rejects_fractional_units():
    purchases = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
            "2026-01-21",
        ]),
        "unidades": [2, 1.5, 2],
    })

    with pytest.raises(ValueError, match="números enteros"):
        calculate_cycles(purchases)


def test_rejects_missing_dates():
    purchases = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": [
            "2026-01-01",
            None,
            "2026-01-21",
        ],
        "unidades": [2, 2, 2],
    })

    with pytest.raises(ValueError, match="fechas vacías o inválidas"):
        calculate_cycles(purchases)


def test_rejects_empty_identifiers():
    purchases = pd.DataFrame({
        "cliente_id": ["C001", " ", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
            "2026-01-21",
        ]),
        "unidades": [2, 2, 2],
    })

    with pytest.raises(ValueError, match="cliente_id.*valores vacíos"):
        calculate_cycles(purchases)


def test_rejects_fully_duplicated_rows():
    purchase = {
        "cliente_id": "C001",
        "sku": "S001",
        "fecha": pd.Timestamp("2026-01-01"),
        "unidades": 2,
    }

    purchases = pd.DataFrame([purchase, purchase, purchase])

    with pytest.raises(ValueError, match="completamente duplicadas"):
        calculate_cycles(purchases)


def test_rejects_missing_required_columns():
    purchases = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "unidades": [2],
    })

    with pytest.raises(ValueError, match="Faltan columnas obligatorias"):
        calculate_cycles(purchases)


def test_rejects_invalid_min_purchases(basic_purchases):
    with pytest.raises(ValueError, match="compras_minimas"):
        calculate_cycles(basic_purchases, min_purchases=0)
