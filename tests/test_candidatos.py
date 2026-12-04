import pandas as pd
import pytest

from src.contactos.candidatos import buscar_sustitutos, calcular_complementos


@pytest.fixture
def catalogo():
    filas = [
        # sku, descripcion, categoria, subcategoria, contenido, unidad, precio, es_medicamento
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
    columnas = [
        "sku", "descripcion", "categoria", "subcategoria", "contenido",
        "unidad", "precio", "es_medicamento",
    ]
    df = pd.DataFrame(filas, columns=columnas)
    df["marca"] = "Marca"
    df["necesidad"] = "uso general"
    df["fragancia"] = "no"
    df["talle"] = ""
    df["etapa"] = ""
    df["fps"] = ""
    df["bajo_receta"] = "no"
    return df


@pytest.fixture
def catalogo_sustitutos(catalogo):
    """Prepara alternativas de la misma subcategoría que el producto original."""
    datos = catalogo.copy()
    skus_misma_subcategoria = ["S1003", "S1004", "S1005", "S1006", "S1007", "S1008"]
    datos.loc[
        datos["sku"].isin(skus_misma_subcategoria), "subcategoria"
    ] = "Shampoo"
    # Este shampoo queda fuera de los límites de contenido.
    datos.loc[datos["sku"] == "S1002", "contenido"] = 600
    return datos


@pytest.fixture
def stock():
    return pd.DataFrame({
        "sku": ["S1001", "S1002", "S1003", "S1004", "S1005",
                "S1006", "S1007", "S1008", "S1009"],
        "unidades": [10, 10, 8, 5, 0, 10, 10, 10, 10],
    })


def test_complementos_calcula_confianza_y_exige_minimo(catalogo):
    compras = pd.DataFrame({
        "ticket_id": ["T1", "T2", "T3", "T4", "T5", "T6",
                      "T1", "T2", "T3", "T4", "T5"],
        "sku": ["S1001"] * 6 + ["S1010"] * 5,
    })
    resultado = calcular_complementos(compras, catalogo, "S1001")
    assert len(resultado) == 1
    fila = resultado.iloc[0]
    assert fila["sku_candidato"] == "S1010"
    assert fila["tickets_compartidos"] == 5
    assert fila["tickets_producto_original"] == 6
    assert fila["confianza"] == pytest.approx(5 / 6)


def test_complementos_cuenta_ticket_unico_aunque_haya_lineas_repetidas(catalogo):
    compras = pd.DataFrame({
        "ticket_id": ["T1", "T1", "T1", "T1", "T2", "T3", "T4", "T5"],
        "sku": ["S1001", "S1001", "S1010", "S1010",
                "S1001", "S1001", "S1001", "S1001"],
    })
    resultado = calcular_complementos(
        compras, catalogo, "S1001", tickets_minimos=1
    )
    fila = resultado.loc[resultado["sku_candidato"] == "S1010"].iloc[0]
    assert fila["tickets_compartidos"] == 1
    assert fila["tickets_producto_original"] == 5
    assert fila["confianza"] == pytest.approx(0.2)


def test_complementos_excluye_misma_subcategoria(catalogo):
    compras = pd.DataFrame({
        "ticket_id": [f"T{i}" for i in range(1, 7)] * 2,
        "sku": ["S1001"] * 6 + ["S1002"] * 6,
    })
    resultado = calcular_complementos(
        compras, catalogo, "S1001", tickets_minimos=5
    )
    assert "S1002" not in resultado["sku_candidato"].tolist()


def test_complementos_ordena_por_confianza_y_respeta_maximo(catalogo):
    tickets = [f"T{i}" for i in range(1, 11)]
    filas = [{"ticket_id": t, "sku": "S1001"} for t in tickets]
    for sku, cantidad in [("S1010", 9), ("S1003", 8), ("S1004", 7),
                          ("S1005", 6), ("S1006", 5), ("S1007", 4)]:
        filas += [{"ticket_id": t, "sku": sku} for t in tickets[:cantidad]]
    resultado = calcular_complementos(
        pd.DataFrame(filas), catalogo, "S1001",
        tickets_minimos=1, max_candidatos=3,
    )
    assert resultado["sku_candidato"].tolist() == ["S1010", "S1003", "S1004"]
    assert resultado["confianza"].tolist() == pytest.approx([0.9, 0.8, 0.7])


def test_complementos_vacio_si_no_hay_tickets_del_original(catalogo):
    compras = pd.DataFrame({"ticket_id": ["T1"], "sku": ["S1010"]})
    resultado = calcular_complementos(compras, catalogo, "S1001")
    assert resultado.empty
    assert "sku_candidato" in resultado.columns


def test_complementos_rechaza_sku_original_inexistente(catalogo):
    compras = pd.DataFrame({"ticket_id": ["T1"], "sku": ["S1001"]})
    with pytest.raises(ValueError, match="no existe en el catálogo"):
        calcular_complementos(compras, catalogo, "S9999")


@pytest.mark.parametrize("kwargs, mensaje", [
    ({"tickets_minimos": 0}, "tickets_minimos"),
    ({"max_candidatos": 0}, "max_candidatos"),
])
def test_complementos_rechaza_parametros_invalidos(catalogo, kwargs, mensaje):
    compras = pd.DataFrame({"ticket_id": ["T1"], "sku": ["S1001"]})
    with pytest.raises(ValueError, match=mensaje):
        calcular_complementos(compras, catalogo, "S1001", **kwargs)


def test_sustitutos_aplica_filtros_y_ordena_por_diferencia_de_precio(catalogo_sustitutos, stock):
    resultado = buscar_sustitutos("S1001", catalogo_sustitutos, stock)
    assert resultado["sku_candidato"].tolist() == ["S1003", "S1004"]
    assert resultado.iloc[0]["stock_disponible"] == 8
    assert resultado.iloc[0]["diferencia_precio"] == pytest.approx(100)


def test_sustitutos_incluye_limites_de_contenido_y_precio(catalogo_sustitutos, stock):
    catalogo_sustitutos.loc[catalogo_sustitutos["sku"] == "S1003", "contenido"] = 300
    catalogo_sustitutos.loc[catalogo_sustitutos["sku"] == "S1003", "precio"] = 1200
    resultado = buscar_sustitutos("S1001", catalogo_sustitutos, stock)
    assert "S1003" in resultado["sku_candidato"].tolist()


def test_sustitutos_excluye_sin_stock_contenido_fuera_de_rango_y_otra_unidad(catalogo_sustitutos, stock):
    resultado = buscar_sustitutos("S1001", catalogo_sustitutos, stock)
    skus = resultado["sku_candidato"].tolist()
    assert "S1005" not in skus
    assert "S1006" not in skus
    assert "S1007" not in skus


def test_sustitutos_excluye_medicamentos_y_formula_infantil(catalogo_sustitutos, stock):
    resultado = buscar_sustitutos("S1001", catalogo_sustitutos, stock)
    assert "S1008" not in resultado["sku_candidato"].tolist()
    assert "S1009" not in resultado["sku_candidato"].tolist()


@pytest.mark.parametrize("sku", ["S1008", "S1009"])
def test_no_busca_sustitutos_para_medicamento_o_formula(catalogo_sustitutos, stock, sku):
    assert buscar_sustitutos(sku, catalogo_sustitutos, stock).empty


def test_sustitutos_vacio_si_no_hay_stock(catalogo_sustitutos, stock):
    stock["unidades"] = 0
    resultado = buscar_sustitutos("S1001", catalogo_sustitutos, stock)
    assert resultado.empty
    assert "sku_candidato" in resultado.columns


def test_sustitutos_rechaza_sku_original_inexistente(catalogo_sustitutos, stock):
    with pytest.raises(ValueError, match="no existe en el catálogo"):
        buscar_sustitutos("S9999", catalogo_sustitutos, stock)


@pytest.mark.parametrize("kwargs, mensaje", [
    ({"tolerancia_contenido": -0.1}, "tolerancia_contenido"),
    ({"tolerancia_contenido": 1}, "tolerancia_contenido"),
    ({"precio_maximo_sobre": -0.1}, "precio_maximo_sobre"),
])
def test_sustitutos_rechaza_parametros_invalidos(catalogo_sustitutos, stock, kwargs, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        buscar_sustitutos("S1001", catalogo_sustitutos, stock, **kwargs)
