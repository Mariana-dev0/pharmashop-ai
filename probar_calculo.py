from src.contactos.calculo import load_parameters, load_purchases, calculate_cycles

parametros = load_parameters("reglas/parametros.yaml")

compras = load_purchases(
    "datos/muestra/tickets.csv",
    "datos/muestra/lineas.csv",
)

print("Primeras compras después de unir los archivos:")
print(compras.head(10))

ciclos = calculate_cycles(
    compras,
    min_purchases=parametros["ciclo_de_recompra"]["compras_minimas"],
)

print("\nCiclos de recompra calculados:")
print(ciclos.to_string(index=False))

output = "datos/muestra/ciclos_recompra.csv"
ciclos.to_csv(output, index=False, date_format="%Y-%m-%d")

print(f"Ciclos calculados: {len(ciclos)}")
print(f"Archivo generado: {output}")
print(ciclos.head(10).to_string(index=False))