import pandas as pd

schedule = pd.read_csv(
    "datos/output/cronograma_contactos.csv",
    parse_dates=["fecha"],
)

cycles = pd.read_csv(
    "datos/output/ciclos_recompra.csv",
    parse_dates=["ultima_compra", "proxima_compra_estimada"],
)

print("\n--- RESUMEN GENERAL ---")
print(f"Ciclos calculados: {len(cycles)}")
print(f"Contactos programados: {len(schedule)}")
print(f"Clientes únicos contactados: {schedule['cliente_id'].nunique()}")

print("\n--- CONTACTOS POR FECHA ---")
print(
    schedule.groupby("fecha")
    .agg(
        contactos=("cliente_id", "size"),
        clientes_unicos=("cliente_id", "nunique"),
        productos=("cantidad_productos", "sum"),
    )
    .to_string()
)

print("\n--- DISTRIBUCIÓN DE PRODUCTOS POR CONTACTO ---")
print(
    schedule["cantidad_productos"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n--- FECHAS ESTIMADAS DE RECOMPRA ---")
print(
    cycles["proxima_compra_estimada"]
    .between("2026-10-03", "2026-10-21")
    .value_counts()
    .to_string()
)

print("\n--- EJEMPLOS DE CICLOS QUE PUEDEN GENERAR CONTACTOS EL 05/10 ---")

cycles["inicio_ventana"] = (
    cycles["proxima_compra_estimada"] - pd.Timedelta(days=2)
)
cycles["fin_ventana"] = (
    cycles["proxima_compra_estimada"] + pd.Timedelta(days=5)
)

candidates_oct_5 = cycles[
    (cycles["inicio_ventana"] <= pd.Timestamp("2026-10-05"))
    & (cycles["fin_ventana"] >= pd.Timestamp("2026-10-05"))
]

print(f"Productos en ventana el 05/10: {len(candidates_oct_5)}")
print(
    candidates_oct_5[
        [
            "cliente_id",
            "sku",
            "ultima_compra",
            "proxima_compra_estimada",
            "inicio_ventana",
            "fin_ventana",
        ]
    ]
    .head(20)
    .to_string(index=False)
)
