from pathlib import Path

import pandas as pd


def _normalizar_si_no(serie: pd.Series) -> pd.Series:
    """Normaliza valores como 'sí', 'si', 'no' para compararlos."""
    return (
        serie.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
    )


def generar_cronograma(
    ciclos: pd.DataFrame,
    clientes: pd.DataFrame,
    catalogo: pd.DataFrame,
    contactos: pd.DataFrame,
    fecha_inicio: str,
    fecha_fin: str,
    dias_antes: int = 2,
    dias_despues: int = 5,
    maximo_contactos: int = 3,
    periodo_dias: int = 30,
) -> pd.DataFrame:
    """
    Genera un cronograma determinístico de contactos.

    Devuelve una fila por cliente y fecha de contacto.
    Los productos de un mismo cliente que correspondan ese día
    se agrupan en una única fila.
    """

    columnas_salida = [
        "fecha",
        "cliente_id",
        "skus",
        "cantidad_productos",
        "motivo",
    ]

    if ciclos.empty:
        return pd.DataFrame(columns=columnas_salida)

    # Copias para no modificar los DataFrames recibidos.
    ciclos = ciclos.copy()
    clientes = clientes.copy()
    catalogo = catalogo.copy()
    contactos = contactos.copy()

    # Convertimos las fechas a datetime para compararlas correctamente.
    ciclos["proxima_compra_estimada"] = pd.to_datetime(
        ciclos["proxima_compra_estimada"]
    )
    contactos["fecha"] = pd.to_datetime(contactos["fecha"])

    inicio = pd.Timestamp(fecha_inicio).normalize()
    fin = pd.Timestamp(fecha_fin).normalize()

    if inicio > fin:
        raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

    # Normalizamos los valores de consentimiento.
    clientes["acepta_contacto_normalizado"] = _normalizar_si_no(
        clientes["acepta_contacto"]
    )

    clientes_elegibles = clientes[
        clientes["acepta_contacto_normalizado"].isin(["si", "sí"])
    ].copy()

    # Excluimos los productos bajo receta.
    # Los demás productos, incluidos los medicamentos de venta libre,
    # pueden aparecer en el cronograma si cumplen las otras condiciones.
    catalogo["bajo_receta_normalizado"] = _normalizar_si_no(
        catalogo["bajo_receta"]
    )

    productos_sin_receta = set(
        catalogo.loc[
            ~catalogo["bajo_receta_normalizado"].isin(["si", "sí"]),
            "sku",
        ].astype(str)
    )

    clientes_permitidos = set(
        clientes_elegibles["cliente_id"].astype(str)
    )

    ciclos["cliente_id"] = ciclos["cliente_id"].astype(str)
    ciclos["sku"] = ciclos["sku"].astype(str)

    # Solo conservamos ciclos de clientes que aceptaron contacto
    # y productos que no requieren receta.
    ciclos = ciclos[
        ciclos["cliente_id"].isin(clientes_permitidos)
        & ciclos["sku"].isin(productos_sin_receta)
    ].copy()

    if ciclos.empty:
        return pd.DataFrame(columns=columnas_salida)

    # Cada producto tiene una ventana propia de contacto.
    ciclos["inicio_ventana"] = (
        ciclos["proxima_compra_estimada"]
        - pd.to_timedelta(dias_antes, unit="D")
    )
    ciclos["fin_ventana"] = (
        ciclos["proxima_compra_estimada"]
        + pd.to_timedelta(dias_despues, unit="D")
    )

    # Preparamos el historial de contactos por cliente.
    contactos["cliente_id"] = contactos["cliente_id"].astype(str)

    historial = {
        cliente_id: list(grupo["fecha"].dt.normalize())
        for cliente_id, grupo in contactos.groupby("cliente_id")
    }

    # Pares cliente-producto que ya fueron incluidos en este cronograma.
    # Como contactos.csv no contiene SKU, no podemos saber si un contacto
    # histórico correspondió a un producto específico.
    pares_contactados = set()

    # Evitamos programar un segundo contacto el mismo día si ya existe
    # uno registrado para ese cliente en contactos.csv.
    clientes_contactados_por_fecha = set(
        zip(
            contactos["cliente_id"],
            contactos["fecha"].dt.normalize(),
        )
    )

    filas_cronograma = []

    for fecha in pd.date_range(inicio, fin, freq="D"):
        # Buscamos los productos cuya ventana incluye este día.
        candidatos = ciclos[
            (ciclos["inicio_ventana"] <= fecha)
            & (ciclos["fin_ventana"] >= fecha)
        ]

        # Quitamos pares ya contactados en este ciclo.
        candidatos = candidatos[
            ~candidatos.apply(
                lambda fila: (
                    fila["cliente_id"],
                    fila["sku"],
                ) in pares_contactados,
                axis=1,
            )
        ]

        if candidatos.empty:
            continue


        # Un cliente puede tener varios productos elegibles el mismo día.
        for cliente_id, grupo in candidatos.groupby("cliente_id"):
            if (cliente_id, fecha) in clientes_contactados_por_fecha:
                continue

            # Incluimos los contactos históricos y los ya programados
            # en los 30 días anteriores, contando el límite inferior.
            limite_inferior = fecha - pd.Timedelta(days=periodo_dias)

            fechas_previas = [
                fecha_contacto
                for fecha_contacto in historial.get(cliente_id, [])
                if limite_inferior <= fecha_contacto < fecha
            ]

            if len(fechas_previas) >= maximo_contactos:
                # No marcamos los productos como contactados:
                # podrán volver a evaluarse al día siguiente.



                continue

            skus = sorted(grupo["sku"].unique())

            filas_cronograma.append(
                {
                    "fecha": fecha,
                    "cliente_id": cliente_id,
                    "skus": ";".join(skus),
                    "cantidad_productos": len(skus),
                    "motivo": "reposicion",
                }
            )

            # Registramos que esos productos ya tuvieron su contacto
            # para este ciclo.
            for sku in skus:
                pares_contactados.add((cliente_id, sku))

            # El nuevo contacto cuenta para el límite de los próximos días.
            historial.setdefault(cliente_id, []).append(fecha)
            clientes_contactados_por_fecha.add((cliente_id, fecha))

    resultado = pd.DataFrame(
        filas_cronograma,
        columns=columnas_salida,
    )

    if not resultado.empty:
        resultado = resultado.sort_values(
            ["fecha", "cliente_id"]
        ).reset_index(drop=True)

    return resultado