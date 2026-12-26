import pandas as pd

from src.contactos.cronograma import generate_schedule


def test_generates_no_contacts_when_there_are_no_cycles():
    cycles = pd.DataFrame()

    customers = pd.DataFrame()
    catalog = pd.DataFrame()
    contacts = pd.DataFrame()

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-05",
        end_date="2026-10-16",
    )

    assert result.empty
    assert list(result.columns) == [
        "fecha",
        "cliente_id",
        "skus",
        "cantidad_productos",
        "motivo",
    ]

def test_excludes_customers_without_consent():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["no"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contacts = pd.DataFrame(columns=["cliente_id", "fecha"])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-05",
        end_date="2026-10-16",
    )

    assert result.empty

def test_excludes_prescription_products():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["sí"],
    })

    contacts = pd.DataFrame(columns=["cliente_id", "fecha"])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-05",
        end_date="2026-10-16",
    )

    assert result.empty

def test_schedules_contact_for_eligible_customer():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contacts = pd.DataFrame(columns=["cliente_id", "fecha"])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-05",
        end_date="2026-10-16",
    )

    assert not result.empty
    assert len(result) == 1
    assert result.iloc[0]["cliente_id"] == "C001"
    assert result.iloc[0]["skus"] == "S001"
    assert result.iloc[0]["cantidad_productos"] == 1
    assert result.iloc[0]["motivo"] == "reposicion"

def test_does_not_schedule_contact_before_window():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contacts = pd.DataFrame(columns=["cliente_id", "fecha"])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-05",
        end_date="2026-10-07",
    )

    assert result.empty

def test_does_not_schedule_contact_after_window():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contacts = pd.DataFrame(columns=["cliente_id", "fecha"])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-16",
        end_date="2026-10-16",
    )

    assert result.empty

def test_does_not_schedule_contact_if_customer_reached_limit():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contacts = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "fecha": pd.to_datetime([
            "2026-09-15",
            "2026-09-25",
            "2026-10-05",
        ]),
    })

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-10",
        end_date="2026-10-10",
    )

    assert result.empty

def test_allows_contact_if_customer_has_not_reached_limit():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-10")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contacts = pd.DataFrame({
        "cliente_id": ["C001", "C001"],
        "fecha": pd.to_datetime([
            "2026-09-15",
            "2026-09-25",
        ]),
    })

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-10",
        end_date="2026-10-10",
    )

    assert len(result) == 1
    assert result.iloc[0]["cliente_id"] == "C001"
    assert result.iloc[0]["skus"] == "S001"

def test_retries_next_day_if_customer_reached_limit():
    cycles = pd.DataFrame({
        "cliente_id": ["C001"],
        "sku": ["S001"],
        "cantidad_compras": [3],
        "ciclo_dias_por_unidad": [10.0],
        "ultima_compra": [pd.Timestamp("2026-09-20")],
        "ultimas_unidades": [1],
        "proxima_compra_estimada": [pd.Timestamp("2026-10-15")],
    })

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001"],
        "bajo_receta": ["no"],
    })

    contacts = pd.DataFrame({
        "cliente_id": ["C001", "C001", "C001"],
        "fecha": pd.to_datetime([
            "2026-09-15",
            "2026-09-25",
            "2026-10-05",
        ]),
    })

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-10",
        end_date="2026-10-16",
    )

    assert len(result) == 1
    assert result.iloc[0]["fecha"] == pd.Timestamp("2026-10-16")
    assert result.iloc[0]["cliente_id"] == "C001"
    assert result.iloc[0]["skus"] == "S001"

def test_groups_same_customer_products_into_one_contact():
    cycles = pd.DataFrame({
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

    customers = pd.DataFrame({
        "cliente_id": ["C001"],
        "acepta_contacto": ["sí"],
    })

    catalog = pd.DataFrame({
        "sku": ["S001", "S002"],
        "bajo_receta": ["no", "no"],
    })

    contacts = pd.DataFrame(columns=["cliente_id", "fecha"])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-10",
        end_date="2026-10-10",
    )

    assert len(result) == 1
    assert result.iloc[0]["cliente_id"] == "C001"
    assert result.iloc[0]["skus"] == "S001;S002"
    assert result.iloc[0]["cantidad_productos"] == 2

def test_does_not_schedule_contact_if_already_contacted_that_day():
    cycles = pd.DataFrame([
        {
            "cliente_id": "C001",
            "sku": "S001",
            "proxima_compra_estimada": "2026-10-10",
        }
    ])

    customers = pd.DataFrame([
        {
            "cliente_id": "C001",
            "acepta_contacto": "sí",
        }
    ])

    catalog = pd.DataFrame([
        {
            "sku": "S001",
            "bajo_receta": "no",
        }
    ])

    contacts = pd.DataFrame([
        {
            "cliente_id": "C001",
            "fecha": "2026-10-10",
        }
    ])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-10",
        end_date="2026-10-10",
    )

    assert result.empty


def test_retries_all_products_if_limit_reached():
    cycles = pd.DataFrame([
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

    customers = pd.DataFrame([
        {
            "cliente_id": "C001",
            "acepta_contacto": "sí",
        }
    ])

    catalog = pd.DataFrame([
        {"sku": "S001", "bajo_receta": "no"},
        {"sku": "S002", "bajo_receta": "no"},
    ])

    contacts = pd.DataFrame([
        {"cliente_id": "C001", "fecha": "2026-09-16"},
        {"cliente_id": "C001", "fecha": "2026-09-26"},
        {"cliente_id": "C001", "fecha": "2026-10-06"},
    ])

    result = generate_schedule(
        cycles=cycles,
        customers=customers,
        catalog=catalog,
        contacts=contacts,
        start_date="2026-10-10",
        end_date="2026-10-17",
    )

    print(result)

    assert len(result) == 1
    assert result.iloc[0]["fecha"] == pd.Timestamp("2026-10-17")
    assert result.iloc[0]["skus"] == "S001;S002"
    assert result.iloc[0]["cantidad_productos"] == 2
