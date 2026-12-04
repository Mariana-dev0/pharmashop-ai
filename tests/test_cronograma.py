import pandas as pd

from src.contactos.cronograma import generar_cronograma


def test_no_genera_contactos_si_no_hay_ciclos():
    ciclos = pd.DataFrame()

    clientes = pd.DataFrame()
    catalogo = pd.DataFrame()
    contactos = pd.DataFrame()

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-05",
        fecha_fin="2026-10-16",
    )

    assert resultado.empty
    assert list(resultado.columns) == [
        "fecha",
        "cliente_id",
        "skus",
        "cantidad_productos",
        "motivo",
    ]

def test_excluye_clientes_que_no_dieron_consentimiento():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["no"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contactos = pd.DataFrame(columns=["cliente_id", "fecha"])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-05",
        fecha_fin="2026-10-16",
    )

    assert resultado.empty

def test_excluye_productos_bajo_receta():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["sí"],
    })

    contactos = pd.DataFrame(columns=["cliente_id", "fecha"])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-05",
        fecha_fin="2026-10-16",
    )

    assert resultado.empty

def test_programa_contacto_para_cliente_elegible():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contactos = pd.DataFrame(columns=["cliente_id", "fecha"])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-05",
        fecha_fin="2026-10-16",
    )

    assert not resultado.empty
    assert len(resultado) == 1
    assert resultado.iloc[0]["cliente_id"] == "C001"
    assert resultado.iloc[0]["skus"] == "S001"
    assert resultado.iloc[0]["cantidad_productos"] == 1
    assert resultado.iloc[0]["motivo"] == "reposicion"

def test_no_programa_contacto_antes_de_la_ventana():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contactos = pd.DataFrame(columns=["cliente_id", "fecha"])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-05",
        fecha_fin="2026-10-07",
    )

    assert resultado.empty   

def test_no_programa_contacto_despues_de_la_ventana():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contactos = pd.DataFrame(columns=["cliente_id", "fecha"])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-16",
        fecha_fin="2026-10-16",
    )

    assert resultado.empty

def test_no_programa_contacto_si_cliente_alcanzo_el_limite():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contactos = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "fecha": pd.to_datetime([
            "2026-09-15",
            "2026-09-25",
            "2026-10-05",
        ]),
    })

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-10",
        fecha_fin="2026-10-10",
    )

    assert resultado.empty

def test_permite_contacto_si_cliente_todavia_no_alcanzo_el_limite():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contactos = pd.DataFrame({
        "cliente_id": ["C001", "C001"],
        "fecha": pd.to_datetime([
            "2026-09-15",
            "2026-09-25",
        ]),
    })

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-10",
        fecha_fin="2026-10-10",
    )

    assert len(resultado) == 1
    assert resultado.iloc[0]["cliente_id"] == "C001"
    assert resultado.iloc[0]["skus"] == "S001"

def test_reintenta_al_dia_siguiente_si_cliente_alcanzo_el_limite():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-15")],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contactos = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "fecha": pd.to_datetime([
            "2026-09-15",
            "2026-09-25",
            "2026-10-05",
        ]),
    })

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-10",
        fecha_fin="2026-10-16",
    )

    assert len(resultado) == 1
    assert resultado.iloc[0]["fecha"] == pd.Timestamp("2026-10-16")
    assert resultado.iloc[0]["cliente_id"] == "C001"
    assert resultado.iloc[0]["skus"] == "S001"

def test_agrupa_productos_del_mismo_cliente_en_un_contacto():
    ciclos = pd.DataFrame({
        "cliente_id": ["C001", "C001"],
        "sku": ["S001", "S002"],
        "cantidad_compras": [3, 4],
        "ciclo_dias_por_unidad": [10.0, 12.0],
        "ultima_compra": [
            pd.Timestamp("2026-09-20"),
            pd.Timestamp("2026-09-18"),
        ],
        "ultimas_unidades": [1, 1],
        "proxima_compra_estimada": [
            pd.Timestamp("2026-10-10"),
            pd.Timestamp("2026-10-10"),
        ],
    })

    clientes = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalogo = pd.DataFrame({
        "sku": ["S001", "S002"],
        "bajo_receta": ["no", "no"],
    })

    contactos = pd.DataFrame(columns=["cliente_id", "fecha"])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-10",
        fecha_fin="2026-10-10",
    )

    assert len(resultado) == 1
    assert resultado.iloc[0]["cliente_id"] == "C001"
    assert resultado.iloc[0]["skus"] == "S001;S002"
    assert resultado.iloc[0]["cantidad_productos"] == 2

def test_no_programa_contacto_si_ya_hubo_contacto_ese_dia():
    ciclos = pd.DataFrame([
        {
            "cliente_id": "C001",
            "sku": "S001",
            "proxima_compra_estimada": "2026-10-10",
        }
    ])

    clientes = pd.DataFrame([
        {
            "cliente_id": "C001",
            "acepta_contacto": "sí",
        }
    ])

    catalogo = pd.DataFrame([
        {
            "sku": "S001",
            "bajo_receta": "no",
        }
    ])

    contactos = pd.DataFrame([
        {
            "cliente_id": "C001",
            "fecha": "2026-10-10",
        }
    ])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-10",
        fecha_fin="2026-10-10",
    )

    assert resultado.empty


def test_reintenta_todos_los_productos_si_se_alcanza_el_limite():
    ciclos = pd.DataFrame([
        {
            "cliente_id": "C001",
            "sku": "S001",
            "proxima_compra_estimada": "2026-10-15",
        },
        {
            "cliente_id": "C001",
            "sku": "S002",
            "proxima_compra_estimada": "2026-10-15",
        },
    ])

    clientes = pd.DataFrame([
        {
            "cliente_id": "C001",
            "acepta_contacto": "sí",
        }
    ])

    catalogo = pd.DataFrame([
        {"sku": "S001", "bajo_receta": "no"},
        {"sku": "S002", "bajo_receta": "no"},
    ])

    contactos = pd.DataFrame([
        {"cliente_id": "C001", "fecha": "2026-09-16"},
        {"cliente_id": "C001", "fecha": "2026-09-26"},
        {"cliente_id": "C001", "fecha": "2026-10-06"},
    ])

    resultado = generar_cronograma(
        ciclos=ciclos,
        clientes=clientes,
        catalogo=catalogo,
        contactos=contactos,
        fecha_inicio="2026-10-10",
        fecha_fin="2026-10-17",
    )

    print(resultado)

    assert len(resultado) == 1
    assert resultado.iloc[0]["fecha"] == pd.Timestamp("2026-10-17")
    assert resultado.iloc[0]["skus"] == "S001;S002"
    assert resultado.iloc[0]["cantidad_productos"] == 2
