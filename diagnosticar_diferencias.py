import pandas as pd


DATE = pd.Timestamp("2026-10-05")
PERIOD_DAYS = 30
MAX_CONTACTS = 3


def normalize_yes_no(series):
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
    )


# Load data.
cycles = pd.read_csv(
    "datos/output/ciclos_recompra.csv",
    dtype={"cliente_id": str, "sku": str},
    parse_dates=["ultima_compra", "proxima_compra_estimada"],
)

customers = pd.read_csv(
    "datos/clientes.csv",
    dtype={"cliente_id": str},
    encoding="utf-8-sig",
)

catalog = pd.read_csv(
    "datos/catalogo.csv",
    dtype={"sku": str},
    encoding="utf-8-sig",
)

contacts = pd.read_csv(
    "datos/contactos.csv",
    dtype={"cliente_id": str},
    parse_dates=["fecha"],
    encoding="utf-8-sig",
)

schedule = pd.read_csv(
    "datos/output/cronograma_contactos.csv",
    dtype={"cliente_id": str, "skus": str},
    parse_dates=["fecha"],
)

# Identify all products whose window includes October 5.
cycles["inicio_ventana"] = (
    cycles["proxima_compra_estimada"] - pd.Timedelta(days=2)
)
cycles["fin_ventana"] = (
    cycles["proxima_compra_estimada"] + pd.Timedelta(days=5)
)

candidates = cycles[
    (cycles["inicio_ventana"] <= DATE)
    & (cycles["fin_ventana"] >= DATE)
].copy()

print("Candidatos iniciales:", len(candidates))

# 1. Consent.
customers["acepta_normalizado"] = normalize_yes_no(
    customers["acepta_contacto"]
)

candidates = candidates.merge(
    customers[["cliente_id", "acepta_normalizado"]],
    on="cliente_id",
    how="left",
    validate="many_to_one",
)

without_consent = candidates[
    ~candidates["acepta_normalizado"].isin(["si"])
]

permitted_candidates = candidates[
    candidates["acepta_normalizado"].isin(["si"])
].copy()

print("Excluidos por falta de consentimiento:", len(without_consent))
print("Después de consentimiento:", len(permitted_candidates))

# 2. Prescription medicines.
catalog["receta_normalizada"] = normalize_yes_no(
    catalog["bajo_receta"]
)

permitted_candidates = permitted_candidates.merge(
    catalog[["sku", "receta_normalizada"]],
    on="sku",
    how="left",
    validate="many_to_one",
)

requires_prescription = permitted_candidates[
    permitted_candidates["receta_normalizada"].isin(["si"])
]

candidates_without_prescription = permitted_candidates[
    ~permitted_candidates["receta_normalizada"].isin(["si"])
].copy()

print("Excluidos por requerir receta:", len(requires_prescription))
print("Después de filtrar receta:", len(candidates_without_prescription))

# 3. Historical contacts during the 30 days before.
contacts["fecha"] = contacts["fecha"].dt.normalize()
prior_contacts = contacts[
    (contacts["fecha"] >= DATE - pd.Timedelta(days=PERIOD_DAYS))
    & (contacts["fecha"] < DATE)
]

contact_counts = prior_contacts.groupby("cliente_id").size()

customers_at_limit = set(
    contact_counts[
        contact_counts >= MAX_CONTACTS
    ].index
)

blocked_candidates = candidates_without_prescription[
    candidates_without_prescription["cliente_id"].isin(customers_at_limit)
]

print(
    "Productos de clientes que ya alcanzaron el límite:",
    len(blocked_candidates),
)

# 4. Products actually scheduled on October 5.
scheduled_today = schedule[schedule["fecha"] == DATE]

scheduled_pairs = set()

for _, row in scheduled_today.iterrows():
    for sku in row["skus"].split(";"):
        scheduled_pairs.add((row["cliente_id"], sku))

print("Contactos programados:", len(scheduled_today))
print(
    "Productos programados:",
    sum(len(row["skus"].split(";")) for _, row in scheduled_today.iterrows()),
)

# 5. Check which eligible products do not appear in the schedule.
not_scheduled = candidates_without_prescription[
    ~candidates_without_prescription.apply(
        lambda row: (row["cliente_id"], row["sku"]) in scheduled_pairs,
        axis=1,
    )
]

print("\nProductos elegibles que no fueron programados:", len(not_scheduled))

print(
    not_scheduled[
        [
            "cliente_id",
            "sku",
            "proxima_compra_estimada",
        ]
    ]
    .head(30)
    .to_string(index=False)
)

print("\nClientes no programados con más contactos históricos:")
print(
    contact_counts.reindex(
        not_scheduled["cliente_id"].unique()
    )
    .dropna()
    .sort_values(ascending=False)
    .head(15)
    .to_string()
)
