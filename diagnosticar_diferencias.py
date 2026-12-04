import pandas as pd


FECHA = pd.Timestamp("2026-10-05")
PERIODO_DIAS = 30
MAXIMO_CONTACTOS = 3


def normalizar_si_no(serie):
    return (
        serie.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
    )


# Cargar datos.
ciclos = pd.read_csv(
    "datos/output/ciclos_recompra.csv",
    dtype={"cliente_id": str, "sku": str},
    parse_dates=["ultima_compra", "proxima_compra_estimada"],
)

clientes = pd.read_csv(
    "datos/clientes.csv",
    dtype={"cliente_id": str},
    encoding="utf-8-sig",
)

catalogo = pd.read_csv(
    "datos/catalogo.csv",
    dtype={"sku": str},
    encoding="utf-8-sig",
)

contactos = pd.read_csv(
    "datos/contactos.csv",
    dtype={"cliente_id": str},
    parse_dates=["fecha"],
    encoding="utf-8-sig",
)

cronograma = pd.read_csv(
    "datos/output/cronograma_contactos.csv",
    dtype={"cliente_id": str, "skus": str},
    parse_dates=["fecha"],
)

# Identificar todos los productos cuya ventana incluye el 5 de octubre.
ciclos["inicio_ventana"] = (
    ciclos["proxima_compra_estimada"] - pd.Timedelta(days=2)
)
ciclos["fin_ventana"] = (
    ciclos["proxima_compra_estimada"] + pd.Timedelta(days=5)
)

candidatos = ciclos[
    (ciclos["inicio_ventana"] <= FECHA)
    & (ciclos["fin_ventana"] >= FECHA)
].copy()

print("Candidatos iniciales:", len(candidatos))

# 1. Consentimiento.
clientes["acepta_normalizado"] = normalizar_si_no(
    clientes["acepta_contacto"]
)

candidatos = candidatos.merge(
    clientes[["cliente_id", "acepta_normalizado"]],
    on="cliente_id",
    how="left",
    validate="many_to_one",
)

sin_permiso = candidatos[
    ~candidatos["acepta_normalizado"].isin(["si"])
]

candidatos_permitidos = candidatos[
    candidatos["acepta_normalizado"].isin(["si"])
].copy()

print("Excluidos por falta de consentimiento:", len(sin_permiso))
print("Después de consentimiento:", len(candidatos_permitidos))

# 2. Medicamentos bajo receta.
catalogo["receta_normalizada"] = normalizar_si_no(
    catalogo["bajo_receta"]
)

candidatos_permitidos = candidatos_permitidos.merge(
    catalogo[["sku", "receta_normalizada"]],
    on="sku",
    how="left",
    validate="many_to_one",
)

bajo_receta = candidatos_permitidos[
    candidatos_permitidos["receta_normalizada"].isin(["si"])
]

candidatos_sin_receta = candidatos_permitidos[
    ~candidatos_permitidos["receta_normalizada"].isin(["si"])
].copy()

print("Excluidos por requerir receta:", len(bajo_receta))
print("Después de filtrar receta:", len(candidatos_sin_receta))

# 3. Contactos históricos durante los 30 días anteriores.
contactos["fecha"] = contactos["fecha"].dt.normalize()
contactos_previos = contactos[
    (contactos["fecha"] >= FECHA - pd.Timedelta(days=PERIODO_DIAS))
    & (contactos["fecha"] < FECHA)
]

conteo_contactos = contactos_previos.groupby("cliente_id").size()

clientes_al_limite = set(
    conteo_contactos[
        conteo_contactos >= MAXIMO_CONTACTOS
    ].index
)

clientes_bloqueados = candidatos_sin_receta[
    candidatos_sin_receta["cliente_id"].isin(clientes_al_limite)
]

print(
    "Productos de clientes que ya alcanzaron el límite:",
    len(clientes_bloqueados),
)

# 4. Productos realmente programados el 5 de octubre.
programados_hoy = cronograma[cronograma["fecha"] == FECHA]

pares_programados = set()

for _, fila in programados_hoy.iterrows():
    for sku in fila["skus"].split(";"):
        pares_programados.add((fila["cliente_id"], sku))

print("Contactos programados:", len(programados_hoy))
print(
    "Productos programados:",
    sum(len(fila["skus"].split(";")) for _, fila in programados_hoy.iterrows()),
)

# 5. Revisar qué productos elegibles no aparecen en el cronograma.
no_programados = candidatos_sin_receta[
    ~candidatos_sin_receta.apply(
        lambda fila: (fila["cliente_id"], fila["sku"]) in pares_programados,
        axis=1,
    )
]

print("\nProductos elegibles que no fueron programados:", len(no_programados))

print(
    no_programados[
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
    conteo_contactos.reindex(
        no_programados["cliente_id"].unique()
    )
    .dropna()
    .sort_values(ascending=False)
    .head(15)
    .to_string()
)