from src.contactos.calculo import load_parameters, load_purchases, calculate_cycles

parameters = load_parameters("reglas/parametros.yaml")

purchases = load_purchases(
    "datos/muestra/tickets.csv",
    "datos/muestra/lineas.csv",
)

print("Primeras compras después de unir los archivos:")
print(purchases.head(10))

cycles = calculate_cycles(
    purchases,
    min_purchases=parameters["ciclo_de_recompra"]["compras_minimas"],
)

print("\nCiclos de recompra calculados:")
print(cycles.to_string(index=False))

output = "datos/muestra/ciclos_recompra.csv"
cycles.to_csv(output, index=False, date_format="%Y-%m-%d")

print(f"Ciclos calculados: {len(cycles)}")
print(f"Archivo generado: {output}")
print(cycles.head(10).to_string(index=False))
