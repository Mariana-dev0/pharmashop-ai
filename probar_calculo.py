from src.contactos.calculo import cargar_parametros, cargar_compras, calcular_ciclos

parametros = cargar_parametros("reglas/parametros.yaml")

compras = cargar_compras(
    "datos/muestra/tickets.csv",
    "datos/muestra/lineas.csv",
)

print("Primeras compras después de unir los archivos:")
print(compras.head(10))

ciclos = calcular_ciclos(
    compras,
    compras_minimas=parametros["ciclo_de_recompra"]["compras_minimas"],
)

print("\nCiclos de recompra calculados:")
print(ciclos.to_string(index=False))

output = "datos/muestra/ciclos_recompra.csv"
ciclos.to_csv(output, index=False, date_format="%Y-%m-%d")

print(f"Ciclos calculados: {len(ciclos)}")
print(f"Archivo generado: {output}")
print(ciclos.head(10).to_string(index=False))