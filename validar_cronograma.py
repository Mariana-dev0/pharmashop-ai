from pathlib import Path
import pandas as pd
import unicodedata

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DIRECTORY = Path("datos")

START_DATE = pd.Timestamp("2026-10-05")
END_DATE = pd.Timestamp("2026-10-16")

DAYS_BEFORE = 2
DAYS_AFTER = 5
MAX_CONTACTS = 3
PERIOD_DAYS = 30


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def normalize_text(value):
    """Normalize text so values such as sí, Sí and si compare equal."""
    if pd.isna(value):
        return ""

    text = str(value).strip().lower()
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )


def normalize_yes_no(series):
    return series.map(normalize_text)


def check(name, condition, detail=""):
    """Print the result of a validation."""
    status = "OK" if condition else "ERROR"
    print(f"[{status}] {name}")

    if detail:
        print(f"      {detail}")

    return bool(condition)


# --------------------------------------------------
# Data loading
# --------------------------------------------------

cycles = pd.read_csv(
    DIRECTORY / "output" / "ciclos_recompra.csv",
    dtype={"cliente_id": str, "sku": str},
    parse_dates=["ultima_compra", "proxima_compra_estimada"],
    encoding="utf-8-sig",
)

schedule = pd.read_csv(
    DIRECTORY / "output" / "cronograma_contactos.csv",
    dtype={"cliente_id": str},
    parse_dates=["fecha"],
    encoding="utf-8-sig",
)

customers = pd.read_csv(
    DIRECTORY / "clientes.csv",
    dtype={"cliente_id": str},
    encoding="utf-8-sig",
)

catalog = pd.read_csv(
    DIRECTORY / "catalogo.csv",
    dtype={"sku": str},
    encoding="utf-8-sig",
)

contacts = pd.read_csv(
    DIRECTORY / "contactos.csv",
    dtype={"cliente_id": str},
    parse_dates=["fecha"],
    encoding="utf-8-sig",
)

# Normalize dates to midnight.
schedule["fecha"] = schedule["fecha"].dt.normalize()
contacts["fecha"] = contacts["fecha"].dt.normalize()

cycles["proxima_compra_estimada"] = (
    cycles["proxima_compra_estimada"].dt.normalize()
)

# Normalize identifiers to avoid format differences.
for df in [cycles, schedule, customers, contacts]:
    df["cliente_id"] = df["cliente_id"].astype(str).str.strip()

for df in [cycles, catalog]:
    df["sku"] = df["sku"].astype(str).str.strip()

# Prepare the reference data.
customers["acepta_normalizado"] = normalize_yes_no(
    customers["acepta_contacto"]
)

catalog["receta_normalizada"] = normalize_yes_no(
    catalog["bajo_receta"]
)

valid_customers = set(
    customers.loc[
        customers["acepta_normalizado"] == "si",
        "cliente_id",
    ]
)

catalog_skus = set(catalog["sku"])

prescription_skus = set(
    catalog.loc[
        catalog["receta_normalizada"] == "si",
        "sku",
    ]
)

# Expand each contact to one row per product.
scheduled_products = schedule.assign(
    sku=schedule["skus"].fillna("").str.split(";")
).explode("sku")

scheduled_products["sku"] = (
    scheduled_products["sku"].astype(str).str.strip()
)

scheduled_products = scheduled_products[
    scheduled_products["sku"] != ""
].copy()

errors = []


def validate(name, condition, detail=""):
    result = check(name, condition, detail)
    if not result:
        errors.append(name)


# --------------------------------------------------
# 1. Validate the period
# --------------------------------------------------

print("\n=== 1. PERÍODO DEL CRONOGRAMA ===")

validate(
    "El cronograma no está vacío",
    not schedule.empty,
)

out_of_range = schedule[
    (schedule["fecha"] < START_DATE)
    | (schedule["fecha"] > END_DATE)
]

validate(
    "Todas las fechas están dentro del período solicitado",
    out_of_range.empty,
    f"Fechas fuera de rango: {len(out_of_range)}",
)


# --------------------------------------------------
# 2. Validate duplicates
# --------------------------------------------------

print("\n=== 2. DUPLICADOS ===")

duplicate_customer_date = schedule[
    schedule.duplicated(
        subset=["cliente_id", "fecha"],
        keep=False,
    )
]

validate(
    "No hay más de un contacto por cliente y fecha",
    duplicate_customer_date.empty,
    f"Filas duplicadas: {len(duplicate_customer_date)}",
)

duplicate_customer_sku = scheduled_products[
    scheduled_products.duplicated(
        subset=["cliente_id", "sku"],
        keep=False,
    )
]

validate(
    "Cada cliente-producto aparece una sola vez en el cronograma",
    duplicate_customer_sku.empty,
    f"Filas duplicadas: {len(duplicate_customer_sku)}",
)


# --------------------------------------------------
# 3. Validate consent and catalog
# --------------------------------------------------

print("\n=== 3. CONSENTIMIENTO Y CATÁLOGO ===")

unknown_customers = set(
    schedule["cliente_id"]
) - set(customers["cliente_id"])

validate(
    "Todos los clientes programados existen",
    not unknown_customers,
    f"Clientes desconocidos: {len(unknown_customers)}",
)

customers_without_consent = set(
    schedule["cliente_id"]
) - valid_customers

validate(
    "Todos los clientes programados dieron su consentimiento",
    not customers_without_consent,
    f"Clientes sin consentimiento: {len(customers_without_consent)}",
)

unknown_skus = (
    set(scheduled_products["sku"]) - catalog_skus
)

validate(
    "Todos los productos programados existen en el catálogo",
    not unknown_skus,
    f"SKU desconocidos: {len(unknown_skus)}",
)

scheduled_prescription_products = scheduled_products[
    scheduled_products["sku"].isin(prescription_skus)
]

validate(
    "No hay productos bajo receta programados",
    scheduled_prescription_products.empty,
    f"Productos bajo receta: {len(scheduled_prescription_products)}",
)

# Missing metadata must not go unnoticed.
skus_missing_prescription_data = set(
    catalog.loc[
        ~catalog["receta_normalizada"].isin(["si", "no"]),
        "sku",
    ]
)

scheduled_missing_prescription_data = (
    set(scheduled_products["sku"]) & skus_missing_prescription_data
)

validate(
    "Todos los productos programados tienen informado el campo bajo_receta",
    not scheduled_missing_prescription_data,
    f"SKU con dato faltante o inválido: {len(scheduled_missing_prescription_data)}",
)


# --------------------------------------------------
# 4. Validate repurchase windows
# --------------------------------------------------

print("\n=== 4. VENTANAS DE RECOMPRA ===")

# Each customer-SKU should have only one calculated cycle.
duplicate_cycles = cycles[
    cycles.duplicated(
        subset=["cliente_id", "sku"],
        keep=False,
    )
]

validate(
    "Hay como máximo un ciclo por cliente y producto",
    duplicate_cycles.empty,
    f"Filas involucradas en duplicados: {len(duplicate_cycles)}",
)

cycles["inicio_ventana"] = (
    cycles["proxima_compra_estimada"]
    - pd.to_timedelta(DAYS_BEFORE, unit="D")
)

cycles["fin_ventana"] = (
    cycles["proxima_compra_estimada"]
    + pd.to_timedelta(DAYS_AFTER, unit="D")
)

cycle_reference = cycles[
    [
        "cliente_id",
        "sku",
        "inicio_ventana",
        "fin_ventana",
    ]
].rename(
    columns={
        "inicio_ventana": "ventana_inicio",
        "fin_ventana": "ventana_fin",
    }
)

products_with_cycle = scheduled_products.merge(
    cycle_reference,
    on=["cliente_id", "sku"],
    how="left",
    validate="many_to_one",
)

without_cycle = products_with_cycle[
    products_with_cycle["ventana_inicio"].isna()
]

validate(
    "Todos los productos programados tienen un ciclo calculado",
    without_cycle.empty,
    f"Productos sin ciclo: {len(without_cycle)}",
)

out_of_window = products_with_cycle[
    products_with_cycle["ventana_inicio"].notna()
    & (
        (products_with_cycle["fecha"] < products_with_cycle["ventana_inicio"])
        | (products_with_cycle["fecha"] > products_with_cycle["ventana_fin"])
    )
]

validate(
    "Todos los contactos respetan la ventana de recompra",
    out_of_window.empty,
    f"Productos fuera de ventana: {len(out_of_window)}",
)


# --------------------------------------------------
# 5. Validate the contact limit
# --------------------------------------------------

print("\n=== 5. LÍMITE DE CONTACTOS ===")

# The full history is combined with the generated schedule.
history = pd.concat(
    [
        contacts[["cliente_id", "fecha"]],
        schedule[["cliente_id", "fecha"]],
    ],
    ignore_index=True,
)

# Normalize again to be safe.
history["cliente_id"] = (
    history["cliente_id"].astype(str).str.strip()
)

history["fecha"] = pd.to_datetime(
    history["fecha"]
).dt.normalize()

excesses = []

# Evaluate each new contact separately.
for row in schedule.itertuples(index=False):
    contact_date = row.fecha
    customer_id = row.cliente_id

    min_date = contact_date - pd.Timedelta(days=PERIOD_DAYS)

    prior_contacts = history[
        (history["cliente_id"] == customer_id)
        & (history["fecha"] >= min_date)
        & (history["fecha"] < contact_date)
    ]

    # Exclude the new contact itself: only earlier ones count.
    if len(prior_contacts) >= MAX_CONTACTS:
        excesses.append(
            {
                "cliente_id": customer_id,
                "fecha": contact_date,
                "contactos_previos": len(prior_contacts),
            }
        )

excesses = pd.DataFrame(excesses)

validate(
    "Ningún contacto supera el límite de tres en los 30 días anteriores",
    excesses.empty,
    f"Contactos que incumplen el límite: {len(excesses)}",
)

# A contact should not be scheduled if the same customer already has
# another historical contact on the same day.
history_dates = set(
    zip(contacts["cliente_id"], contacts["fecha"])
)

contacts_duplicated_in_history = schedule[
    schedule.apply(
        lambda row: (
            row["cliente_id"],
            row["fecha"],
        ) in history_dates,
        axis=1,
    )
]

validate(
    "No hay contactos programados en una fecha ya registrada para ese cliente",
    contacts_duplicated_in_history.empty,
    f"Contactos coincidentes con el historial: {len(contacts_duplicated_in_history)}",
)


# --------------------------------------------------
# 6. Validate output consistency
# --------------------------------------------------

print("\n=== 6. CONSISTENCIA DE LA SALIDA ===")

counted_products = int(
    schedule["cantidad_productos"].sum()
)

actual_products = len(scheduled_products)

validate(
    "cantidad_productos coincide con los SKU incluidos",
    counted_products == actual_products,
    f"Declarados: {counted_products}; encontrados: {actual_products}",
)

# Detect lists with repeated SKUs within the same contact.
lists_with_duplicates = 0

for skus in schedule["skus"].fillna(""):
    sku_list = [sku.strip() for sku in skus.split(";") if sku.strip()]
    if len(sku_list) != len(set(sku_list)):
        lists_with_duplicates += 1

validate(
    "No hay SKU repetidos dentro de un mismo contacto",
    lists_with_duplicates == 0,
    f"Contactos con SKU repetidos: {lists_with_duplicates}",
)


# --------------------------------------------------
# 7. Summary
# --------------------------------------------------

print("\n=== RESUMEN FINAL ===")

print(f"Filas de contactos programados: {len(schedule)}")
print(f"Clientes únicos: {schedule['cliente_id'].nunique()}")
print(f"Productos programados: {actual_products}")
print(f"Validaciones fallidas: {len(errors)}")

if errors:
    print("\nHay validaciones que requieren revisión:")
    for error in errors:
        print(f"- {error}")
else:
    print("\nTodas las validaciones pasaron correctamente.")
