from pathlib import Path
import pandas as pd
import unicodedata

# --------------------------------------------------
# Configuración
# --------------------------------------------------

DIRECTORIO = Path("datos")

FECHA_INICIO = pd.Timestamp("2026-10-05")
FECHA_FIN = pd.Timestamp("2026-10-16")

DIAS_ANTES = 2
DIAS_DESPUES = 5
MAXIMO_CONTACTOS = 3
PERIODO_DIAS = 30


# --------------------------------------------------
# Funciones auxiliares
# --------------------------------------------------

def normalizar_texto(valor):
    """Normaliza textos para comparar valores como sí, Sí y si."""
    if pd.isna(valor):
        return ""

    texto = str(valor).strip().lower()
    return "".join(
        caracter
        for caracter in unicodedata.normalize("NFKD", texto)
        if not unicodedata.combining(caracter)
    )


def normalizar_si_no(serie):
    return serie.map(normalizar_texto)


def comprobar(nombre, condicion, detalle=""):
    """Imprime el resultado de una validación."""
    estado = "OK" if condicion else "ERROR"
    print(f"[{estado}] {nombre}")

    if detalle:
        print(f"      {detalle}")

    return bool(condicion)


# --------------------------------------------------
# Carga de datos
# --------------------------------------------------

ciclos = pd.read_csv(
    DIRECTORIO / "output" / "ciclos_recompra.csv",
    dtype={"cliente_id": str, "sku": str},
    parse_dates=["ultima_compra", "proxima_compra_estimada"],
    encoding="utf-8-sig",
)

cronograma = pd.read_csv(
    DIRECTORIO / "output" / "cronograma_contactos.csv",
    dtype={"cliente_id": str},
    parse_dates=["fecha"],
    encoding="utf-8-sig",
)

clientes = pd.read_csv(
    DIRECTORIO / "clientes.csv",
    dtype={"cliente_id": str},
    encoding="utf-8-sig",
)

catalogo = pd.read_csv(
    DIRECTORIO / "catalogo.csv",
    dtype={"sku": str},
    encoding="utf-8-sig",
)

contactos = pd.read_csv(
    DIRECTORIO / "contactos.csv",
    dtype={"cliente_id": str},
    parse_dates=["fecha"],
    encoding="utf-8-sig",
)

# Normalizar fechas a medianoche.
cronograma["fecha"] = cronograma["fecha"].dt.normalize()
contactos["fecha"] = contactos["fecha"].dt.normalize()

ciclos["proxima_compra_estimada"] = (
    ciclos["proxima_compra_estimada"].dt.normalize()
)

# Normalizar identificadores para evitar diferencias de formato.
for df in [ciclos, cronograma, clientes, contactos]:
    df["cliente_id"] = df["cliente_id"].astype(str).str.strip()

for df in [ciclos, catalogo]:
    df["sku"] = df["sku"].astype(str).str.strip()

# Preparar los datos de referencia.
clientes["acepta_normalizado"] = normalizar_si_no(
    clientes["acepta_contacto"]
)

catalogo["receta_normalizada"] = normalizar_si_no(
    catalogo["bajo_receta"]
)

clientes_validos = set(
    clientes.loc[
        clientes["acepta_normalizado"] == "si",
        "cliente_id",
    ]
)

skus_catalogo = set(catalogo["sku"])

skus_bajo_receta = set(
    catalogo.loc[
        catalogo["receta_normalizada"] == "si",
        "sku",
    ]
)

# Expandir cada contacto a una fila por producto.
productos_programados = cronograma.assign(
    sku=cronograma["skus"].fillna("").str.split(";")
).explode("sku")

productos_programados["sku"] = (
    productos_programados["sku"].astype(str).str.strip()
)

productos_programados = productos_programados[
    productos_programados["sku"] != ""
].copy()

errores = []


def validar(nombre, condicion, detalle=""):
    resultado = comprobar(nombre, condicion, detalle)
    if not resultado:
        errores.append(nombre)


# --------------------------------------------------
# 1. Validar el período
# --------------------------------------------------

print("\n=== 1. PERÍODO DEL CRONOGRAMA ===")

validar(
    "El cronograma no está vacío",
    not cronograma.empty,
)

fuera_de_rango = cronograma[
    (cronograma["fecha"] < FECHA_INICIO)
    | (cronograma["fecha"] > FECHA_FIN)
]

validar(
    "Todas las fechas están dentro del período solicitado",
    fuera_de_rango.empty,
    f"Fechas fuera de rango: {len(fuera_de_rango)}",
)


# --------------------------------------------------
# 2. Validar duplicados
# --------------------------------------------------

print("\n=== 2. DUPLICADOS ===")

duplicados_cliente_fecha = cronograma[
    cronograma.duplicated(
        subset=["cliente_id", "fecha"],
        keep=False,
    )
]

validar(
    "No hay más de un contacto por cliente y fecha",
    duplicados_cliente_fecha.empty,
    f"Filas duplicadas: {len(duplicados_cliente_fecha)}",
)

duplicados_cliente_sku = productos_programados[
    productos_programados.duplicated(
        subset=["cliente_id", "sku"],
        keep=False,
    )
]

validar(
    "Cada cliente-producto aparece una sola vez en el cronograma",
    duplicados_cliente_sku.empty,
    f"Filas duplicadas: {len(duplicados_cliente_sku)}",
)


# --------------------------------------------------
# 3. Validar consentimiento y catálogo
# --------------------------------------------------

print("\n=== 3. CONSENTIMIENTO Y CATÁLOGO ===")

clientes_desconocidos = set(
    cronograma["cliente_id"]
) - set(clientes["cliente_id"])

validar(
    "Todos los clientes programados existen",
    not clientes_desconocidos,
    f"Clientes desconocidos: {len(clientes_desconocidos)}",
)

clientes_sin_permiso = set(
    cronograma["cliente_id"]
) - clientes_validos

validar(
    "Todos los clientes programados dieron su consentimiento",
    not clientes_sin_permiso,
    f"Clientes sin consentimiento: {len(clientes_sin_permiso)}",
)

skus_desconocidos = (
    set(productos_programados["sku"]) - skus_catalogo
)

validar(
    "Todos los productos programados existen en el catálogo",
    not skus_desconocidos,
    f"SKU desconocidos: {len(skus_desconocidos)}",
)

productos_receta_programados = productos_programados[
    productos_programados["sku"].isin(skus_bajo_receta)
]

validar(
    "No hay productos bajo receta programados",
    productos_receta_programados.empty,
    f"Productos bajo receta: {len(productos_receta_programados)}",
)

# Los metadatos faltantes no deberían pasar inadvertidos.
skus_sin_dato_receta = set(
    catalogo.loc[
        ~catalogo["receta_normalizada"].isin(["si", "no"]),
        "sku",
    ]
)

recetas_sin_dato_programadas = (
    set(productos_programados["sku"]) & skus_sin_dato_receta
)

validar(
    "Todos los productos programados tienen informado el campo bajo_receta",
    not recetas_sin_dato_programadas,
    f"SKU con dato faltante o inválido: {len(recetas_sin_dato_programadas)}",
)


# --------------------------------------------------
# 4. Validar ventanas de recompra
# --------------------------------------------------

print("\n=== 4. VENTANAS DE RECOMPRA ===")

# Un cliente-SKU debería tener un solo ciclo calculado.
ciclos_duplicados = ciclos[
    ciclos.duplicated(
        subset=["cliente_id", "sku"],
        keep=False,
    )
]

validar(
    "Hay como máximo un ciclo por cliente y producto",
    ciclos_duplicados.empty,
    f"Filas involucradas en duplicados: {len(ciclos_duplicados)}",
)

ciclos["inicio_ventana"] = (
    ciclos["proxima_compra_estimada"]
    - pd.to_timedelta(DIAS_ANTES, unit="D")
)

ciclos["fin_ventana"] = (
    ciclos["proxima_compra_estimada"]
    + pd.to_timedelta(DIAS_DESPUES, unit="D")
)

referencia_ciclos = ciclos[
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

productos_con_ciclo = productos_programados.merge(
    referencia_ciclos,
    on=["cliente_id", "sku"],
    how="left",
    validate="many_to_one",
)

sin_ciclo = productos_con_ciclo[
    productos_con_ciclo["ventana_inicio"].isna()
]

validar(
    "Todos los productos programados tienen un ciclo calculado",
    sin_ciclo.empty,
    f"Productos sin ciclo: {len(sin_ciclo)}",
)

fuera_de_ventana = productos_con_ciclo[
    productos_con_ciclo["ventana_inicio"].notna()
    & (
        (productos_con_ciclo["fecha"] < productos_con_ciclo["ventana_inicio"])
        | (productos_con_ciclo["fecha"] > productos_con_ciclo["ventana_fin"])
    )
]

validar(
    "Todos los contactos respetan la ventana de recompra",
    fuera_de_ventana.empty,
    f"Productos fuera de ventana: {len(fuera_de_ventana)}",
)


# --------------------------------------------------
# 5. Validar el límite de contactos
# --------------------------------------------------

print("\n=== 5. LÍMITE DE CONTACTOS ===")

# El historial completo se combina con el cronograma generado.
historial = pd.concat(
    [
        contactos[["cliente_id", "fecha"]],
        cronograma[["cliente_id", "fecha"]],
    ],
    ignore_index=True,
)

# Normalizar otra vez por seguridad.
historial["cliente_id"] = (
    historial["cliente_id"].astype(str).str.strip()
)

historial["fecha"] = pd.to_datetime(
    historial["fecha"]
).dt.normalize()

excesos = []

# Evaluar cada contacto nuevo por separado.
for fila in cronograma.itertuples(index=False):
    fecha = fila.fecha
    cliente_id = fila.cliente_id

    fecha_minima = fecha - pd.Timedelta(days=PERIODO_DIAS)

    contactos_previos = historial[
        (historial["cliente_id"] == cliente_id)
        & (historial["fecha"] >= fecha_minima)
        & (historial["fecha"] < fecha)
    ]

    # Excluir el propio contacto nuevo: solo cuentan los anteriores.
    if len(contactos_previos) >= MAXIMO_CONTACTOS:
        excesos.append(
            {
                "cliente_id": cliente_id,
                "fecha": fecha,
                "contactos_previos": len(contactos_previos),
            }
        )

excesos = pd.DataFrame(excesos)

validar(
    "Ningún contacto supera el límite de tres en los 30 días anteriores",
    excesos.empty,
    f"Contactos que incumplen el límite: {len(excesos)}",
)

# No debería programarse un contacto si ya existe otro histórico
# para el mismo cliente y día.
historial_fechas = set(
    zip(contactos["cliente_id"], contactos["fecha"])
)

contactos_duplicados_con_historial = cronograma[
    cronograma.apply(
        lambda fila: (
            fila["cliente_id"],
            fila["fecha"],
        ) in historial_fechas,
        axis=1,
    )
]

validar(
    "No hay contactos programados en una fecha ya registrada para ese cliente",
    contactos_duplicados_con_historial.empty,
    f"Contactos coincidentes con el historial: {len(contactos_duplicados_con_historial)}",
)


# --------------------------------------------------
# 6. Validar consistencia de la salida
# --------------------------------------------------

print("\n=== 6. CONSISTENCIA DE LA SALIDA ===")

productos_contados = int(
    cronograma["cantidad_productos"].sum()
)

productos_reales = len(productos_programados)

validar(
    "cantidad_productos coincide con los SKU incluidos",
    productos_contados == productos_reales,
    f"Declarados: {productos_contados}; encontrados: {productos_reales}",
)

# Detectar listas con SKU repetidos dentro del mismo contacto.
listas_con_duplicados = 0

for skus in cronograma["skus"].fillna(""):
    lista = [sku.strip() for sku in skus.split(";") if sku.strip()]
    if len(lista) != len(set(lista)):
        listas_con_duplicados += 1

validar(
    "No hay SKU repetidos dentro de un mismo contacto",
    listas_con_duplicados == 0,
    f"Contactos con SKU repetidos: {listas_con_duplicados}",
)


# --------------------------------------------------
# 7. Resumen
# --------------------------------------------------

print("\n=== RESUMEN FINAL ===")

print(f"Filas de contactos programados: {len(cronograma)}")
print(f"Clientes únicos: {cronograma['cliente_id'].nunique()}")
print(f"Productos programados: {productos_reales}")
print(f"Validaciones fallidas: {len(errores)}")

if errores:
    print("\nHay validaciones que requieren revisión:")
    for error in errores:
        print(f"- {error}")
else:
    print("\nTodas las validaciones pasaron correctamente.")