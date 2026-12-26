from pathlib import Path

import pandas as pd

from src.contactos.calculo import (
    load_purchases,
    load_parameters,
    calculate_cycles,
)
from src.contactos.cronograma import generate_schedule


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos"

# 1. Read parameters.
parameters = load_parameters(
    BASE_DIR / "reglas" / "parametros.yaml"
)

# 2. Load tickets and lines and join them.
purchases = load_purchases(
    DATA_DIR / "tickets.csv",
    DATA_DIR / "lineas.csv",
)

# 3. Calculate the repurchase cycles.
cycles = calculate_cycles(
    purchases,
    min_purchases=parameters["ciclo_de_recompra"]["compras_minimas"],
)

cycles.to_csv(
    DATA_DIR / "output" / "ciclos_recompra.csv",
    index=False,
    date_format="%Y-%m-%d",
)

# 4. Load the data the schedule needs.
customers = pd.read_csv(
    DATA_DIR / "clientes.csv",
    encoding="utf-8-sig",
)

catalog = pd.read_csv(
    DATA_DIR / "catalogo.csv",
    encoding="utf-8-sig",
    dtype={"sku": str},
)

contacts = pd.read_csv(
    DATA_DIR / "contactos.csv",
    encoding="utf-8-sig",
    parse_dates=["fecha"],
)

# 5. Generate the schedule.
contact_window = parameters["ventana_de_contacto"]
contact_limits = parameters["limite_de_contactos"]

schedule = generate_schedule(
    cycles=cycles,
    customers=customers,
    catalog=catalog,
    contacts=contacts,
    start_date="2026-10-05",
    end_date="2026-10-16",
    days_before=contact_window["dias_antes"],
    days_after=contact_window["dias_despues"],
    max_contacts=contact_limits["maximo"],
    period_days=contact_limits["periodo_dias"],
)

# 6. Save the results.
output_path = DATA_DIR / "output" / "cronograma_contactos.csv"

schedule.to_csv(
    output_path,
    index=False,
    date_format="%Y-%m-%d",
)

print(f"Ciclos calculados: {len(cycles)}")
print(f"Contactos programados: {len(schedule)}")
print(f"Archivo generado: {output_path}")

if not schedule.empty:
    print(schedule.to_string(index=False))
else:
    print(
        "No hay contactos programados para el período. "
        "Revisá los datos y los criterios de elegibilidad."
    )
