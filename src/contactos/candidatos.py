from __future__ import annotations

import unicodedata
from typing import Iterable

import pandas as pd


def _validar_columnas(
    datos: pd.DataFrame,
    requeridas: Iterable[str],
    nombre: str,
) -> None:
    """Comprueba que un DataFrame tenga las columnas necesarias."""
    faltantes = set(requeridas) - set(datos.columns)
    if faltantes:
        raise ValueError(
            f"Faltan columnas obligatorias en {nombre}: {sorted(faltantes)}"
        )


def _normalizar_texto(valor: object) -> str:
    """Normaliza texto para comparar valores sin distinguir mayúsculas o tildes."""
    if pd.isna(valor):
        return ""
    texto = str(valor).strip().lower()
    return "".join(
        caracter
        for caracter in unicodedata.normalize("NFKD", texto)
        if not unicodedata.combining(caracter)
    )


def _normalizar_si_no(serie: pd.Series) -> pd.Series:
    """Devuelve valores normalizados: 'si', 'no' o cadena vacía."""
    return serie.map(_normalizar_texto)


def _catalogo_unico(catalogo: pd.DataFrame) -> pd.DataFrame:
    _validar_columnas(catalogo, ["sku", "subcategoria"], "catalogo")

    datos = catalogo.copy()
    datos["sku"] = datos["sku"].astype("string").str.strip()

    if datos["sku"].isna().any() or datos["sku"].eq("").any():
        raise ValueError("El catálogo contiene SKU vacíos.")

    if datos["sku"].duplicated().any():
        raise ValueError("El catálogo contiene SKU duplicados.")

    return datos


def _es_medicamento_o_formula(fila: pd.Series) -> bool:
    """Identifica productos que no pueden ofrecerse como complemento/sustituto.

    Si el catálogo incluye un campo de receta, solo se considera seguro cuando
    declara explícitamente que NO requiere receta. Los valores desconocidos se
    bloquean para evitar que un dato incompleto habilite una recomendación.
    """
    es_medicamento = _normalizar_texto(
        fila.get("es_medicamento", "no")
    ) in {"si", "sí", "true", "1"}

    campos_receta = {"bajo_receta", "requiere_receta", "receta"}
    campos_presentes = [
        (columna, valor)
        for columna, valor in fila.items()
        if _normalizar_texto(columna) in campos_receta
    ]
    requiere_receta = False
    if campos_presentes:
        valores_no = {"no", "false", "0", "sin receta"}
        # Se bloquea si cualquiera de los campos indica receta o contiene
        # un valor que no permite confirmar explícitamente que no la requiere.
        requiere_receta = any(
            _normalizar_texto(valor) not in valores_no
            for _, valor in campos_presentes
        )

    texto_categoria = " ".join(
        _normalizar_texto(fila.get(columna, ""))
        for columna in ("categoria", "subcategoria", "descripcion", "descripción")
    )
    es_categoria_medicamento = any(
        termino in texto_categoria
        for termino in ("medicamento", "medicamentos", "farmaco", "farmacos")
    )
    es_formula_infantil = any(
        termino in texto_categoria
        for termino in (
            "formula infantil", "formulas infantiles", "leche infantil",
            "leche maternizada", "formula para lactantes",
        )
    )

    return (
        es_medicamento
        or requiere_receta
        or es_categoria_medicamento
        or es_formula_infantil
    )


def calcular_complementos(
    compras: pd.DataFrame,
    catalogo: pd.DataFrame,
    sku_original: str,
    tickets_minimos: int = 5,
    max_candidatos: int = 5,
) -> pd.DataFrame:
    """
    Calcula productos complementarios comprados junto con un SKU.

    La confianza se define como:
        tickets con el SKU original y el candidato
        ------------------------------------------------
        tickets únicos que contienen el SKU original

    Se consideran tickets únicos, aunque un SKU aparezca repetido en las
    líneas del mismo ticket. Solo se incluyen productos de otra subcategoría.
    Esta función no filtra por stock: esa validación corresponde al agente.

    Devuelve los candidatos ordenados por confianza descendente y, en caso
    de empate, por cantidad de tickets compartidos descendente y SKU.
    """
    if tickets_minimos < 1:
        raise ValueError("tickets_minimos debe ser mayor o igual a 1.")
    if max_candidatos < 1:
        raise ValueError("max_candidatos debe ser mayor o igual a 1.")

    _validar_columnas(compras, ["ticket_id", "sku"], "compras")
    catalogo_datos = _catalogo_unico(catalogo)

    sku_original = str(sku_original).strip()
    producto_original = catalogo_datos.loc[
        catalogo_datos["sku"].eq(sku_original)
    ]

    if producto_original.empty:
        raise ValueError(f"El SKU original '{sku_original}' no existe en el catálogo.")

    subcategoria_original = producto_original.iloc[0]["subcategoria"]

    datos = compras[["ticket_id", "sku"]].copy()
    datos["ticket_id"] = datos["ticket_id"].astype("string").str.strip()
    datos["sku"] = datos["sku"].astype("string").str.strip()
    datos = datos.dropna(subset=["ticket_id", "sku"])
    datos = datos[
        datos["ticket_id"].ne("") & datos["sku"].ne("")
    ].drop_duplicates(["ticket_id", "sku"])

    tickets_originales = datos.loc[
        datos["sku"].eq(sku_original), "ticket_id"
    ].drop_duplicates()
    total_tickets_original = int(tickets_originales.nunique())

    columnas_estadisticas = [
        "sku_original",
        "sku_candidato",
        "tickets_compartidos",
        "tickets_producto_original",
        "confianza",
    ]
    columnas_catalogo = [
        columna for columna in catalogo_datos.columns if columna != "sku"
    ]
    columnas_salida = columnas_estadisticas + columnas_catalogo

    if total_tickets_original == 0:
        return pd.DataFrame(columns=columnas_salida)

    tickets_con_original = set(tickets_originales)
    compras_relevantes = datos[
        datos["ticket_id"].isin(tickets_con_original)
        & datos["sku"].ne(sku_original)
    ]

    conteos = (
        compras_relevantes.groupby("sku")["ticket_id"]
        .nunique()
        .rename("tickets_compartidos")
        .reset_index()
        .rename(columns={"sku": "sku_candidato"})
    )

    conteos = conteos[
        conteos["tickets_compartidos"] >= tickets_minimos
    ]

    if conteos.empty:
        return pd.DataFrame(columns=columnas_salida)

    # Incorporar los atributos del catálogo antes de aplicar las exclusiones.
    # Antes de este merge, conteos solo contiene SKU y cantidad de tickets,
    # por lo que no era posible detectar medicamentos ni fórmulas infantiles.
    conteos["sku_candidato"] = conteos["sku_candidato"].astype("string")
    conteos = conteos.merge(
        catalogo_datos,
        left_on="sku_candidato",
        right_on="sku",
        how="inner",
        validate="one_to_one",
    )

    # Un único filtro para medicamentos, productos bajo receta y fórmulas.
    if not conteos.empty:
        conteos = conteos[
            ~conteos.apply(_es_medicamento_o_formula, axis=1)
        ]
    conteos = conteos[
        conteos["subcategoria"].astype("string").str.strip()
        != str(subcategoria_original).strip()
    ]

    if conteos.empty:
        return pd.DataFrame(columns=columnas_salida)

    conteos["sku_original"] = sku_original
    conteos["tickets_producto_original"] = total_tickets_original
    conteos["confianza"] = (
        conteos["tickets_compartidos"] / total_tickets_original
    )

    conteos = conteos.sort_values(
        ["confianza", "tickets_compartidos", "sku_candidato"],
        ascending=[False, False, True],
        kind="stable",
    ).head(max_candidatos)

    return conteos[columnas_salida].reset_index(drop=True)


def buscar_sustitutos(
    sku_original: str,
    catalogo: pd.DataFrame,
    stock: pd.DataFrame,
    tolerancia_contenido: float = 0.25,
    precio_maximo_sobre: float = 0.20,
) -> pd.DataFrame:
    """
    Busca sustitutos técnicamente posibles para un producto.

    Filtros aplicados:
    - misma subcategoría;
    - SKU distinto al original;
    - stock mayor que cero;
    - misma unidad;
    - contenido dentro de la tolerancia porcentual;
    - precio no superior al máximo porcentual configurado.

    No filtra por necesidad, talle ni FPS: el agente debe validar esos
    atributos según las reglas de la casa. Medicamentos y fórmulas infantiles
    nunca se devuelven como sustitutos.
    """
    if not 0 <= tolerancia_contenido < 1:
        raise ValueError("tolerancia_contenido debe estar entre 0 (incluido) y 1.")
    if precio_maximo_sobre < 0:
        raise ValueError("precio_maximo_sobre debe ser mayor o igual a 0.")

    catalogo_datos = _catalogo_unico(catalogo)
    _validar_columnas(
        catalogo_datos,
        ["contenido", "unidad", "precio"],
        "catalogo",
    )
    _validar_columnas(stock, ["sku", "unidades"], "stock")

    sku_original = str(sku_original).strip()
    original = catalogo_datos.loc[
        catalogo_datos["sku"].eq(sku_original)
    ]

    if original.empty:
        raise ValueError(f"El SKU original '{sku_original}' no existe en el catálogo.")

    columnas_estadisticas = [
        "sku_original",
        "sku_candidato",
        "stock_disponible",
        "contenido_original",
        "contenido_candidato",
        "precio_original",
        "precio_candidato",
        "diferencia_precio",
    ]
    columnas_catalogo = [
        columna
        for columna in catalogo_datos.columns
        if columna != "sku"
    ]
    columnas_salida = columnas_estadisticas + columnas_catalogo

    producto = original.iloc[0]
    if _es_medicamento_o_formula(producto):
        return pd.DataFrame(columns=columnas_salida)

    contenido_original = pd.to_numeric(
        pd.Series([producto["contenido"]]), errors="coerce"
    ).iloc[0]
    precio_original = pd.to_numeric(
        pd.Series([producto["precio"]]), errors="coerce"
    ).iloc[0]

    if pd.isna(contenido_original) or contenido_original <= 0:
        raise ValueError("El contenido del producto original debe ser numérico y mayor que cero.")
    if pd.isna(precio_original) or precio_original < 0:
        raise ValueError("El precio del producto original debe ser numérico y no negativo.")

    stock_datos = stock[["sku", "unidades"]].copy()
    stock_datos["sku"] = stock_datos["sku"].astype("string").str.strip()
    stock_datos["unidades"] = pd.to_numeric(
        stock_datos["unidades"], errors="coerce"
    )

    if stock_datos["unidades"].isna().any():
        raise ValueError("La columna 'unidades' de stock contiene valores no numéricos.")

    # Si hubiera más de una fila por SKU, se consolida el stock disponible.
    stock_datos = (
        stock_datos.groupby("sku", as_index=False)
        .agg(unidades=("unidades", "sum"))
    )

    candidatos = catalogo_datos[
        catalogo_datos["sku"].ne(sku_original)
        & catalogo_datos["subcategoria"].astype("string").str.strip().eq(
            str(producto["subcategoria"]).strip()
        )
        & catalogo_datos["unidad"].map(_normalizar_texto).eq(
            _normalizar_texto(producto["unidad"])
        )
    ].copy()

    candidatos = candidatos.merge(
        stock_datos,
        on="sku",
        how="left",
        validate="one_to_one",
    )
    candidatos["unidades"] = candidatos["unidades"].fillna(0)

    candidatos["contenido"] = pd.to_numeric(
        candidatos["contenido"], errors="coerce"
    )
    candidatos["precio"] = pd.to_numeric(
        candidatos["precio"], errors="coerce"
    )

    candidatos = candidatos[
        (candidatos["unidades"] > 0)
        & candidatos["contenido"].notna()
        & (candidatos["contenido"] > 0)
        & candidatos["precio"].notna()
        & (candidatos["precio"] >= 0)
    ]

    minimo_contenido = contenido_original * (1 - tolerancia_contenido)
    maximo_contenido = contenido_original * (1 + tolerancia_contenido)
    maximo_precio = precio_original * (1 + precio_maximo_sobre)

    candidatos = candidatos[
        candidatos["contenido"].between(
            minimo_contenido, maximo_contenido, inclusive="both"
        )
        & (candidatos["precio"] <= maximo_precio)
    ]

    candidatos = candidatos[
        ~candidatos.apply(_es_medicamento_o_formula, axis=1)
    ]

    if candidatos.empty:
        return pd.DataFrame(columns=columnas_salida)

    candidatos["sku_original"] = sku_original
    candidatos["sku_candidato"] = candidatos["sku"]
    candidatos["stock_disponible"] = candidatos["unidades"].astype(int)
    candidatos["contenido_original"] = contenido_original
    candidatos["contenido_candidato"] = candidatos["contenido"]
    candidatos["precio_original"] = precio_original
    candidatos["precio_candidato"] = candidatos["precio"]
    candidatos["diferencia_precio"] = (
        candidatos["precio_candidato"] - precio_original
    ).abs()

    candidatos = candidatos.sort_values(
        ["diferencia_precio", "sku_candidato"],
        ascending=[True, True],
        kind="stable",
    )

    return candidatos[columnas_salida].reset_index(drop=True)
