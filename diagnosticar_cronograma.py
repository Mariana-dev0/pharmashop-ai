import pandas as pd

cronograma = pd.read_csv(
    "datos/output/cronograma_contactos.csv",
    parse_dates=["fecha"],
)

ciclos = pd.read_csv(
    "datos/output/ciclos_recompra.csv",
    parse_dates=["ultima_compra", "proxima_compra_estimada"],
)

print("\n--- RESUMEN GENERAL ---")
print(f"Ciclos calculados: {len(ciclos)}")
print(f"Contactos programados: {len(cronograma)}")
print(f"Clientes únicos contactados: {cronograma['cliente_id'].nunique()}")

print("\n--- CONTACTOS POR FECHA ---")
print(
    cronograma.groupby("fecha")
    .agg(
        contactos=("cliente_id", "size"),
        clientes_unicos=("cliente_id", "nunique"),
        productos=("cantidad_productos", "sum"),
    )
    .to_string()
)

print("\n--- DISTRIBUCIÓN DE PRODUCTOS POR CONTACTO ---")
print(
    cronograma["cantidad_productos"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n--- FECHAS ESTIMADAS DE RECOMPRA ---")
print(
    ciclos["proxima_compra_estimada"]
    .between("2026-10-03", "2026-10-21")
    .value_counts()
    .to_string()
)

print("\n--- EJEMPLOS DE CICLOS QUE PUEDEN GENERAR CONTACTOS EL 05/10 ---")

ciclos["inicio_ventana"] = (
    ciclos["proxima_compra_estimada"] - pd.Timedelta(days=2)
)
ciclos["fin_ventana"] = (
    ciclos["proxima_compra_estimada"] + pd.Timedelta(days=5)
)

candidatos_5_octubre = ciclos[
    (ciclos["inicio_ventana"] <= pd.Timestamp("2026-10-05"))
    & (ciclos["fin_ventana"] >= pd.Timestamp("2026-10-05"))
]

print(f"Productos en ventana el 05/10: {len(candidatos_5_octubre)}")
print(
    candidatos_5_octubre[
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