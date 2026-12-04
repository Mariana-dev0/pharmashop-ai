from pathlib import Path

import pandas as pd

from src.contactos.calculo import (
    cargar_compras,
    cargar_parametros,
    calcular_ciclos,
)
from src.contactos.cronograma import generar_cronograma


BASE_DIR = Path(__file__).resolve().parent
DATOS_DIR = BASE_DIR / "datos"

# 1. Leer parámetros.
parametros = cargar_parametros(
    BASE_DIR / "reglas" / "parametros.yaml"
)

# 2. Cargar tickets y líneas y unirlos.
compras = cargar_compras(
    DATOS_DIR / "tickets.csv",
    DATOS_DIR / "lineas.csv",
)

# 3. Calcular los ciclos de recompra.
ciclos = calcular_ciclos(
    compras,
    compras_minimas=parametros["ciclo_de_recompra"]["compras_minimas"],
)

ciclos.to_csv(
    DATOS_DIR / "output" / "ciclos_recompra.csv",
    index=False,
    date_format="%Y-%m-%d",
)

# 4. Cargar los datos que necesita el cronograma.
clientes = pd.read_csv(
    DATOS_DIR / "clientes.csv",
    encoding="utf-8-sig",
)

catalogo = pd.read_csv(
    DATOS_DIR / "catalogo.csv",
    encoding="utf-8-sig",
    dtype={"sku": str},
)

contactos = pd.read_csv(
    DATOS_DIR / "contactos.csv",
    encoding="utf-8-sig",
    parse_dates=["fecha"],
)

# 5. Generar el cronograma.
ventana = parametros["ventana_de_contacto"]
limites = parametros["limite_de_contactos"]

cronograma = generar_cronograma(
    ciclos=ciclos,
    clientes=clientes,
    catalogo=catalogo,
    contactos=contactos,
    fecha_inicio="2026-10-05",
    fecha_fin="2026-10-16",
    dias_antes=ventana["dias_antes"],
    dias_despues=ventana["dias_despues"],
    maximo_contactos=limites["maximo"],
    periodo_dias=limites["periodo_dias"],
)

# 6. Guardar los resultados.
salida = DATOS_DIR / "output" / "cronograma_contactos.csv"

cronograma.to_csv(
    salida,
    index=False,
    date_format="%Y-%m-%d",
)

print(f"Ciclos calculados: {len(ciclos)}")
print(f"Contactos programados: {len(cronograma)}")
print(f"Archivo generado: {salida}")

if not cronograma.empty:
    print(cronograma.to_string(index=False))
else:
    print(
        "No hay contactos programados para el período. "
        "Revisá los datos y los criterios de elegibilidad."
    )