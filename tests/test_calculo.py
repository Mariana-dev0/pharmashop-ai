import pandas as pd
import pytest

from src.contactos.calculo import calcular_ciclos


@pytest.fixture
def compras_basicas():
    """Compras de un cliente que permiten calcular un ciclo conocido."""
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


def test_no_calcula_ciclo_con_menos_de_tres_compras():
    """Un cliente-producto con solo dos compras no genera un ciclo."""
    compras = pd.DataFrame({
        "cliente_id": ["C001", "C001"],
        "sku": ["S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-11",
        ]),
        "unidades": [2, 2],
    })

    resultado = calcular_ciclos(compras, compras_minimas=3)

    assert resultado.empty


def test_calcula_ciclo_con_tres_compras(compras_basicas):
    """Verifica el cálculo del ciclo y la próxima fecha estimada."""
    resultado = calcular_ciclos(compras_basicas, compras_minimas=3)

    assert len(resultado) == 1

    ciclo = resultado.iloc[0]

    # Intervalo 1: 10 días / 2 unidades = 5 días por unidad.
    # Intervalo 2: 20 días / 2 unidades = 10 días por unidad.
    # Mediana: (5 + 10) / 2 = 7.5.
    assert ciclo["ciclo_dias_por_unidad"] == pytest.approx(7.5)

    # Última compra: 2026-01-31, con 4 unidades.
    # 7.5 * 4 = 30 días.
    assert ciclo["ultima_compra"] == pd.Timestamp("2026-01-31")
    assert ciclo["ultimas_unidades"] == 4
    assert ciclo["proxima_compra_estimada"] == pd.Timestamp("2026-03-02")


def test_redondea_mitad_de_dia_hacia_arriba():
    """Un resultado de 1.5 días se redondea a 2 días."""
    compras = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "sku": ["S001", "S001", "S001"],
        "fecha": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
        ]),
        "unidades": [2, 2, 3],
    })

    resultado = calcular_ciclos(compras, compras_minimas=3)

    ciclo = resultado.iloc[0]

    # Ambos intervalos: 1 día / 2 unidades = 0.5.
    # Ciclo: 0.5 días por unidad.
    # Próxima fecha: 0.5 * 3 = 1.5 días, redondeados a 2.
    assert ciclo["ciclo_dias_por_unidad"] == pytest.approx(0.5)
    assert ciclo["proxima_compra_estimada"] == pd.Timestamp("2026-01-05")


def test_calcula_cada_cliente_producto_por_separado():
    """No mezcla las compras de distintos clientes o productos."""
    compras = pd.DataFrame({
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

    resultado = calcular_ciclos(compras, compras_minimas=3)

    assert len(resultado) == 2
    assert set(resultado["cliente_id"]) == {"C001", "C002"}

    ciclos = resultado.set_index("cliente_id")["ciclo_dias_por_unidad"]

    assert ciclos["C001"] == pytest.approx(10)
    assert ciclos["C002"] == pytest.approx(10)


def test_el_orden_de_entrada_no_cambia_el_resultado(compras_basicas):
    """La función ordena las compras por fecha antes de calcular."""
    ordenadas = calcular_ciclos(compras_basicas, compras_minimas=3)

    desordenadas = calcular_ciclos(
        compras_basicas.sample(frac=1, random_state=42),
        compras_minimas=3,
    )

    columnas = [
        "cliente_id",
        "sku",
        "ciclo_dias_por_unidad",
        "ultima_compra",
        "ultimas_unidades",
        "proxima_compra_estimada",
    ]

    pd.testing.assert_frame_equal(
        ordenadas[columnas].reset_index(drop=True),
        desordenadas[columnas].reset_index(drop=True),
    )


def test_devuelve_resultado_vacio_si_no_hay_compras():
    """Un DataFrame sin compras no debe provocar un error."""
    compras = pd.DataFrame({
        "cliente_id": pd.Series(dtype="str"),
        "sku": pd.Series(dtype="str"),
        "fecha": pd.Series(dtype="datetime64[ns]"),
        "unidades": pd.Series(dtype="int"),
    })

    resultado = calcular_ciclos(compras, compras_minimas=3)

    assert resultado.empty

def test_resultado_vacio_conserva_las_columnas_esperadas():
    """Un resultado vacío debe conservar el esquema de salida."""
    compras = pd.DataFrame({
        "cliente_id": pd.Series(dtype="str"),
        "sku": pd.Series(dtype="str"),
        "fecha": pd.Series(dtype="datetime64[ns]"),
        "unidades": pd.Series(dtype="int"),
    })

    resultado = calcular_ciclos(compras, compras_minimas=3)

    columnas_esperadas = [
        "cliente_id",
        "sku",
        "cantidad_compras",
        "ciclo_dias_por_unidad",
        "ultima_compra",
        "ultimas_unidades",
        "proxima_compra_estimada",
    ]

    assert resultado.empty
    assert resultado.columns.tolist() == columnas_esperadas

def test_rechaza_unidades_iguales_a_cero():
    compras = pd.DataFrame({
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
        calcular_ciclos(compras)


def test_rechaza_unidades_negativas():
    compras = pd.DataFrame({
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
        calcular_ciclos(compras)


def test_rechaza_unidades_no_numericas():
    compras = pd.DataFrame({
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
        calcular_ciclos(compras)


def test_rechaza_unidades_fraccionarias():
    compras = pd.DataFrame({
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
        calcular_ciclos(compras)


def test_rechaza_fechas_faltantes():
    compras = pd.DataFrame({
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
        calcular_ciclos(compras)


def test_rechaza_identificadores_vacios():
    compras = pd.DataFrame({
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
        calcular_ciclos(compras)


def test_rechaza_filas_completamente_duplicadas():
    compra = {
        "cliente_id": "C001",
        "sku": "S001",
        "fecha": pd.Timestamp("2026-01-01"),
        "unidades": 2,
    }

    compras = pd.DataFrame([compra, compra, compra])

    with pytest.raises(ValueError, match="completamente duplicadas"):
        calcular_ciclos(compras)


def test_rechaza_columnas_obligatorias_faltantes():
    compras = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "unidades": [2],
    })

    with pytest.raises(ValueError, match="Faltan columnas obligatorias"):
        calcular_ciclos(compras)


def test_rechaza_compras_minimas_invalidas(compras_basicas):
    with pytest.raises(ValueError, match="compras_minimas"):
        calcular_ciclos(compras_basicas, compras_minimas=0)