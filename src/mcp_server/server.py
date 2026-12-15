import json, sys, yaml
import re
import unicodedata
from pathlib import Path
from threading import RLock
from uuid import uuid4

import pandas as pd
from mcp.server.mcpserver import MCPServer


ROOT_DIR = Path(__file__).resolve().parents[2]

# Permite importar módulos del proyecto al ejecutar el servidor MCP.
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.contactos.candidatos import (
    calculate_complements,
    find_substitutes as calcular_sustitutos,
)

DATA_DIR = ROOT_DIR / "datos"
CONVERSATIONS_FILE = ROOT_DIR / "conversaciones" / "conversaciones.json"
STATE_DIR = ROOT_DIR / "conversaciones"
CART_FILE = STATE_DIR / "carritos.json"
MEMORY_FILE = STATE_DIR / "memoria_clientes.json"
PENDING_FILE = STATE_DIR / "propuestas_carrito.json"
DECISIONS_FILE = STATE_DIR / "decisiones.json"


mcp = MCPServer("personal-shopper")
_LOCK = RLock()


# Identificadores de las reglas
REGLAS_VALIDAS = {
    "CONTACTO_01",
    "CONTACTO_02",
    "CARRITO_01",
    "CARRITO_02",
    "MEDICAMENTOS_01",
    "MEDICAMENTOS_02",
    "MEDICAMENTOS_03",
    "FORMULAS_01",
    "SUSTITUTOS_01",
    "SUSTITUTOS_02",
    "COMPLEMENTOS_01",
    "COMPLEMENTOS_02",
    "PREFERENCIAS_01",
    "PREFERENCIAS_02",
    "PREFERENCIAS_03",
    "DESCUENTOS_01",
    "DESCUENTOS_02",
}

TIPOS_DECISION = {
    "reposicion",
    "sustituto",
    "complemento",
    "derivacion",
    "sin_oferta",
}

RESULTADOS_DECISION = {
    "recomendado",
    "sin_candidato_valido",
    "derivado",
}


def load_csv(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    return pd.read_csv(
        path,
        dtype={"cliente_id": str, "sku": str, "ticket_id": str},
    )


# Carga de datos
clientes = load_csv("clientes.csv")
catalogo = load_csv("catalogo.csv")
stock = load_csv("stock.csv")
lineas = load_csv("lineas.csv")
cronograma = load_csv("output/cronograma_contactos.csv")
ciclos = load_csv("output/ciclos_recompra.csv")


# Carga de parámetros
PARAMETROS_FILE = ROOT_DIR / "reglas" / "parametros.yaml"

with PARAMETROS_FILE.open(encoding="utf-8") as archivo:
    parametros = yaml.safe_load(archivo)

parametros_complementos = parametros["complementos"]
parametros_sustitutos = parametros["busqueda_de_sustitutos"]



# Carga de conversaciones
with CONVERSATIONS_FILE.open(encoding="utf-8") as archivo:
    conversaciones = json.load(archivo)


def _read_json(path: Path, default):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return default
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        raise RuntimeError(f"No se pudo leer el archivo de estado: {path}")


def _save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    temporary.replace(path)


def clean_values(record: dict) -> dict:
    result = {}
    for key, value in record.items():
        if pd.isna(value):
            result[key] = None
        elif hasattr(value, "item"):
            result[key] = value.item()
        else:
            result[key] = value
    return result


def get_record(df: pd.DataFrame, column: str, value: str) -> dict | None:
    matches = df[df[column].astype(str).str.strip() == str(value).strip()]
    if matches.empty:
        return None
    return clean_values(matches.iloc[0].to_dict())


def split_skus(value: str) -> list[str]:
    return [s.strip() for s in str(value).replace(";", ",").split(",") if s.strip()]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).lower().strip())
    return "".join(c for c in text if not unicodedata.combining(c))


def _conversation_belongs_to_customer(conversation_id: str, customer_id: str) -> bool:
    conversation_id = str(conversation_id or "").strip()
    customer_id = str(customer_id or "").strip()
    if not conversation_id or not customer_id:
        return False
    return any(
        str(c.get("conversacion_id", "")).strip() == conversation_id
        and str(c.get("cliente_id", "")).strip() == customer_id
        for c in conversaciones
    )


def _customer_is_valid(customer_id: str) -> bool:
    return get_record(clientes, "cliente_id", customer_id) is not None


def _is_prescription_product(product: dict) -> bool:
    # Fail closed: only allow if the catalog explicitly declares that no prescription is required.
    for field, value in product.items():
        if normalize_text(field) in {"bajo_receta", "requiere_receta", "receta"}:
            normalized = normalize_text(value)
            if normalized in {"no", "false", "0", "sin receta"}:
                return False
            if normalized in {"si", "true", "1", "bajo receta", "receta"}:
                return True
    return True




def _compact_candidate(record: dict) -> dict:
    """Keeps only the attributes useful to decide whether a candidate is valid."""
    allowed = {
        "sku", "sku_candidato", "nombre", "producto", "descripcion",
        "marca", "subcategoria", "categoria", "necesidad", "uso",
        "talle", "fps", "contenido", "contenido_ml", "contenido_g",
        "contenido_gr", "presentacion", "fragancia", "bajo_receta",
        "requiere_receta", "receta", "tipo_producto", "unidades",
        "stock", "stock_disponible", "unidades_disponibles", "precio", "precio_venta",
    }
    compact = {}
    for key, value in record.items():
        key_norm = normalize_text(key).replace(" ", "_")
        if key_norm in allowed or key_norm.startswith((
            "contenido_", "fps_", "talle_", "necesidad_", "fragancia_"
        )):
            compact[key] = value
    return compact


def _is_infant_formula_product(product: dict) -> bool:
    text = normalize_text(" ".join(str(v) for v in product.values() if v is not None))
    return any(t in text for t in ("formula infantil", "leche maternizada", "formula para lactantes"))

def _brand_rejected_by_customer(customer_id: str, product: dict) -> bool:
    """
    Checks whether the product's brand is included in the explicit
    restrictions saved for the customer.
    """
    product_brand = normalize_text(product.get("marca", "")).strip()

    # If we cannot identify the brand, we do not block by brand.
    if not product_brand:
        return False

    with _LOCK:
        memories = _read_json(MEMORY_FILE, {})
        memory = memories.get(
            str(customer_id).strip(),
            {"preferencias": [], "restricciones": [], "no_contactar": False},
        )

    restrictions = memory.get("restricciones", [])

    for restriction in restrictions:
        text = normalize_text(restriction).strip()

        # Recognizes explicit restrictions of the form:
        # "No quiere productos de la marca NATIVA".
        if "marca" in text and product_brand in text:
            return True

        # Also covers a restriction that is just the brand name,
        # for example: "NATIVA".
        if text == product_brand:
            return True

    return False

def _validate_purchasable_product(sku: str, quantity: int) -> tuple[dict | None, dict | None, str | None]:
    if not isinstance(quantity, int) or quantity < 1 or quantity > 20:
        return None, None, "La cantidad debe ser un entero entre 1 y 20."
    product = get_record(catalogo, "sku", sku)
    if product is None:
        return None, None, f"No existe el SKU {sku} en el catálogo."
    if _is_prescription_product(product):
        return None, None, "No puedo agregar productos que requieren receta al carrito."
    availability = get_record(stock, "sku", sku)
    if availability is None:
        return None, None, "No hay información de stock para este producto."
    try:
        units = int(availability.get("unidades", 0))
    except (TypeError, ValueError):
        return None, None, "El stock informado no es válido."
    if units < quantity:
        return None, None, f"Stock insuficiente: hay {units} unidades disponibles."
    return product, availability, None


@mcp.tool()
def obtener_cliente(cliente_id: str) -> dict:
    """Obtiene los datos de un cliente a partir de su identificador."""
    cliente = get_record(clientes, "cliente_id", cliente_id)
    if cliente is None:
        return {"encontrado": False, "mensaje": f"No existe el cliente {cliente_id}."}
    return {"encontrado": True, "cliente": cliente}


@mcp.tool()
def obtener_contacto(conversacion_id: str) -> dict:
    """Obtiene el contacto programado y los productos propuestos para la conversación."""
    conversacion = next((c for c in conversaciones if c["conversacion_id"] == conversacion_id), None)
    if conversacion is None:
        return {"encontrado": False, "mensaje": f"No existe la conversación {conversacion_id}."}
    cliente_id, fecha = conversacion["cliente_id"], conversacion["fecha"]
    contactos = cronograma[(cronograma["cliente_id"].astype(str) == cliente_id) & (cronograma["fecha"].astype(str).str[:10] == fecha)]
    if contactos.empty:
        return {"encontrado": False, "mensaje": f"No se encontró contacto programado para {cliente_id} el {fecha}."}
    productos = []
    for _, contacto in contactos.iterrows():
        for sku in split_skus(contacto["skus"]):
            productos.append({"sku": sku, "producto": get_record(catalogo, "sku", sku), "stock": get_record(stock, "sku", sku)})
    return {"encontrado": True, "conversacion_id": conversacion_id, "cliente_id": cliente_id, "fecha": fecha, "motivo": contactos.iloc[0]["motivo"], "productos": productos}


@mcp.tool()
def consultar_producto(sku: str) -> dict:
    """Consulta la información de un producto del catálogo por SKU."""
    producto = get_record(catalogo, "sku", sku)
    if producto is None:
        return {"encontrado": False, "mensaje": f"No existe el producto {sku}."}
    return {"encontrado": True, "producto": producto}


@mcp.tool()
def consultar_stock(sku: str) -> dict:
    """Consulta las unidades disponibles de un producto."""
    disponibilidad = get_record(stock, "sku", sku)
    if disponibilidad is None:
        return {"encontrado": False, "mensaje": f"No hay información de stock para {sku}."}
    try:
        unidades = int(disponibilidad["unidades"])
    except (KeyError, TypeError, ValueError):
        return {"encontrado": False, "mensaje": "El dato de stock no es válido."}
    return {"encontrado": True, "sku": sku, "unidades_disponibles": unidades}


@mcp.tool()
def buscar_complementos(cliente_id: str, sku_original: str) -> str:
    """Busca complementos y excluye subcategorías que el cliente ya compra habitualmente."""

    cliente_id = str(cliente_id).strip()
    sku_original = str(sku_original).strip()

    if not _customer_is_valid(cliente_id):
        return json.dumps({
            "error": "Cliente inexistente o inválido."
        }, ensure_ascii=False)

    if get_record(catalogo, "sku", sku_original) is None:
        return json.dumps({
            "error": "El producto original no existe en el catálogo."
        }, ensure_ascii=False)

    candidatos = calculate_complements(
        purchases=lineas,
        catalog=catalogo,
        original_sku=sku_original,
        min_tickets=parametros_complementos["tickets_minimos"],
        max_candidates=parametros_complementos["candidatos"],
    )

    if candidatos.empty:
        return json.dumps({
            "mensaje": "No se encontraron complementos candidatos.",
            "candidatos": [],
        }, ensure_ascii=False)

    # SKU de productos que el cliente compra habitualmente.
    ciclos_cliente = ciclos[
        ciclos["cliente_id"].astype(str) == cliente_id
    ]

    skus_habituales = set(
        ciclos_cliente["sku"].astype(str)
    )

    # Subcategorías correspondientes a esos SKU.
    subcategorias_habituales = set(
        catalogo[
            catalogo["sku"].astype(str).isin(skus_habituales)
        ]["subcategoria"].dropna()
    )

    # Excluir candidatos de subcategorías que el cliente ya compra.
    candidatos = candidatos[
        ~candidatos["subcategoria"].isin(subcategorias_habituales)
    ].copy()

    registros = []
    for registro in candidatos.to_dict(orient="records"):
        candidato = clean_values(registro)
        sku_candidato = str(candidato.get("sku_candidato") or candidato.get("sku") or "").strip()
        fila_stock = get_record(stock, "sku", sku_candidato) if sku_candidato else None
        if fila_stock is not None:
            candidato["unidades_disponibles"] = fila_stock.get("unidades")
        registros.append(_compact_candidate(candidato))

    return json.dumps({
        "mensaje": (
            "Candidatos complementarios calculados. "
            "Verificá stock, carrito, preferencias y reglas de la casa "
            "antes de recomendar."
        ),
        "candidatos": registros,
    }, ensure_ascii=False)




#####################################

@mcp.tool()
def buscar_sustitutos(sku_original: str) -> dict:
    """
    Busca sustitutos técnicamente posibles para un producto.

    Devuelve los datos del producto original y los candidatos
    para que el agente pueda validar necesidad, talle y FPS.
    """
    sku_original = str(sku_original).strip()

    # Recuperar el producto original completo.
    producto_original = get_record(catalogo, "sku", sku_original)

    if producto_original is None:
        return {
            "encontrado": False,
            "sku_original": sku_original,
            "producto_original": None,
            "candidatos": [],
            "mensaje": f"No existe el producto {sku_original} en el catálogo.",
        }

    try:
        resultado = calcular_sustitutos(
            original_sku=sku_original,
            catalog=catalogo,
            stock=stock,
            content_tolerance=float(
                parametros_sustitutos["tolerancia_contenido"]
            ),
            max_price_over=float(
                parametros_sustitutos["precio_maximo_sobre"]
            ),
        )

        # Preparar los candidatos.
        candidatos = [
            _compact_candidate(clean_values(registro))
            for registro in resultado.to_dict(orient="records")
        ]

        # Preparar también los atributos del producto original.
        original_compacto = _compact_candidate(producto_original)

        ################
        # Diagnóstico: producto original.
        print("\n[DIAGNÓSTICO PRODUCTO ORIGINAL]", file=sys.stderr)
        print(
            json.dumps(original_compacto, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        print("================================\n", file=sys.stderr)

        ################
        respuesta = {
            "encontrado": True,
            "sku_original": sku_original,
            "producto_original": original_compacto,
            "cantidad_candidatos": len(candidatos),
            "candidatos": candidatos,
            "mensaje": (
                "Se incluyen los datos del producto original y los candidatos. "
                "El agente debe comparar la necesidad del candidato con la del "
                "original y validar talle, FPS y preferencias del cliente, "
                "según corresponda."
                if candidatos
                else "No se encontraron sustitutos que cumplan los criterios."
            ),
        }


        # Diagnóstico: respuesta completa de buscar_sustitutos.
        print("\n[RESPUESTA COMPLETA DE BUSCAR_SUSTITUTOS]", file=sys.stderr)
        print(
            json.dumps(respuesta, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        print("==========================================\n", file=sys.stderr)


        return respuesta
        ################
 

    except (KeyError, TypeError, ValueError) as error:
        return {
            "encontrado": False,
            "sku_original": sku_original,
            "producto_original": _compact_candidate(producto_original),
            "candidatos": [],
            "mensaje": f"No se pudieron calcular los sustitutos: {error}",
        }
#####################################

@mcp.tool()
def registrar_decision(
    conversacion_id: str,
    cliente_id: str,
    tipo_decision: str,
    resultado: str,
    reglas_aplicadas: list[str],
    sku_original: str = "",
    candidatos_evaluados: list[str] = None,
    sku_elegido: str = "",
    criterios: list[str] = None,
    explicacion_cliente: str = "",
) -> dict:
    """
    Registra una decisión tomada por el agente durante una conversación.

    Tipos de decisión:
    - reposicion
    - sustituto
    - complemento
    - derivacion
    - sin_oferta

    Resultados:
    - recomendado
    - sin_candidato_valido
    - derivado

    El SKU elegido, cuando existe, debe pertenecer a los candidatos
    evaluados, excepto en una reposición.
    """

    conversacion_id = str(conversacion_id).strip()
    cliente_id = str(cliente_id).strip()
    tipo_decision = normalize_text(tipo_decision)
    resultado = normalize_text(resultado)

    sku_original = str(sku_original or "").strip()
    sku_elegido = str(sku_elegido or "").strip()
    explicacion_cliente = str(explicacion_cliente or "").strip()

    candidatos_evaluados = [
        str(sku).strip()
        for sku in (candidatos_evaluados or [])
        if str(sku).strip()
    ]

    criterios = [
        str(criterio).strip()
        for criterio in (criterios or [])
        if str(criterio).strip()
    ]

    reglas_aplicadas = [
        str(regla).strip()
        for regla in (reglas_aplicadas or [])
        if str(regla).strip()
    ]

    # Validar que la conversación exista y pertenezca al cliente.
    conversacion = next(
        (
            c for c in conversaciones
            if str(c.get("conversacion_id")) == conversacion_id
        ),
        None,
    )

    if conversacion is None:
        return {
            "ok": False,
            "mensaje": "La conversación no existe.",
        }

    if str(conversacion.get("cliente_id")) != cliente_id:
        return {
            "ok": False,
            "mensaje": "La conversación no corresponde al cliente indicado.",
        }

    if not _customer_is_valid(cliente_id):
        return {
            "ok": False,
            "mensaje": "Cliente inexistente o inválido.",
        }

    # Validar tipo de decisión.
    if tipo_decision not in TIPOS_DECISION:
        return {
            "ok": False,
            "mensaje": f"Tipo de decisión inválido: {tipo_decision}.",
        }

    # Validar resultado.
    if resultado not in RESULTADOS_DECISION:
        return {
            "ok": False,
            "mensaje": f"Resultado inválido: {resultado}.",
        }

    # Validar identificadores de reglas.
    reglas_desconocidas = set(reglas_aplicadas) - REGLAS_VALIDAS

    if reglas_desconocidas:
        return {
            "ok": False,
            "mensaje": (
                "Se incluyeron identificadores de reglas desconocidos: "
                f"{sorted(reglas_desconocidas)}"
            ),
        }

    if not reglas_aplicadas:
        return {
            "ok": False,
            "mensaje": "Debe indicarse al menos una regla aplicada.",
        }

    # Validar que las decisiones de recomendación tengan un producto.
    if resultado == "recomendado" and not sku_elegido:
        return {
            "ok": False,
            "mensaje": "Una decisión recomendada debe indicar el SKU elegido.",
        }

    # El producto recomendado debe pertenecer a los candidatos evaluados.
    # La reposición del producto original es la excepción.
    if (
        resultado == "recomendado"
        and tipo_decision in {"sustituto", "complemento"}
        and sku_elegido not in candidatos_evaluados
    ):
        return {
            "ok": False,
            "mensaje": (
                "El SKU elegido no pertenece a la lista de candidatos evaluados."
            ),
        }

    # Verificar que los SKU registrados existan en el catálogo.
    skus_a_validar = (
        candidatos_evaluados
        + ([sku_original] if sku_original else [])
        + ([sku_elegido] if sku_elegido else [])
    )

    for sku in set(skus_a_validar):
        if get_record(catalogo, "sku", sku) is None:
            return {
                "ok": False,
                "mensaje": f"El SKU {sku} no existe en el catálogo.",
            }

    from datetime import datetime

    registro = {
        "decision_id": str(uuid4()),
        "conversacion_id": conversacion_id,
        "cliente_id": cliente_id,
        "fecha_hora": datetime.now().astimezone().isoformat(),
        "tipo_decision": tipo_decision,
        "resultado": resultado,
        "sku_original": sku_original or None,
        "candidatos_evaluados": candidatos_evaluados,
        "sku_elegido": sku_elegido or None,
        "criterios": criterios,
        "reglas_aplicadas": reglas_aplicadas,
        "explicacion_cliente": explicacion_cliente,
    }

    with _LOCK:
        decisiones = _read_json(DECISIONS_FILE, [])

        if not isinstance(decisiones, list):
            return {
                "ok": False,
                "mensaje": "El archivo de decisiones tiene un formato inválido.",
            }

        decisiones.append(registro)
        _save_json(DECISIONS_FILE, decisiones)

    return {
        "ok": True,
        "decision_id": registro["decision_id"],
        "mensaje": "Decisión registrada correctamente.",
    }


@mcp.tool()
def ver_carrito(cliente_id: str) -> dict:
    """Consulta el carrito persistente del cliente."""
    if not _customer_is_valid(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    with _LOCK:
        carritos = _read_json(CART_FILE, {})
        return {"ok": True, "cliente_id": cliente_id, "items": carritos.get(cliente_id, [])}


@mcp.tool()
def obtener_propuestas_pendientes(cliente_id: str, conversacion_id: str) -> dict:
    """Devuelve propuestas pendientes asociadas a un cliente y conversación."""
    if not _customer_is_valid(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado.", "propuestas": []}
    conversacion_id = str(conversacion_id).strip()
    if not _conversation_belongs_to_customer(conversacion_id, cliente_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente.", "propuestas": []}

    with _LOCK:
        propuestas = _read_json(PENDING_FILE, {})
        resultado = []
        for propuesta_id, propuesta in propuestas.items():
            if (
                propuesta.get("cliente_id") == cliente_id
                and str(propuesta.get("conversacion_id") or "").strip() == conversacion_id
                and propuesta.get("estado") == "pendiente"
            ):
                resultado.append({
                    "propuesta_id": propuesta_id,
                    "sku": str(propuesta.get("sku", "")),
                    "cantidad": int(propuesta.get("cantidad", 0)),
                    "accion": propuesta.get("accion", "agregar"),
                    "estado": "pendiente",
                })

    return {
        "ok": True,
        "cliente_id": cliente_id,
        "conversacion_id": conversacion_id,
        "propuestas": resultado,
    }


@mcp.tool()
def proponer_producto_carrito(cliente_id: str, sku: str, cantidad: int = 1, reposicion_solicitada: bool = False, conversacion_id: str = '') -> dict:
    """Prepara una propuesta de agregar un producto; no modifica el carrito hasta confirmación explícita."""
    if not _customer_is_valid(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    if not _conversation_belongs_to_customer(conversacion_id, cliente_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente; no se creó la propuesta."}
   
    ###############
    producto, _, error = _validate_purchasable_product(sku, cantidad)
    if error:
        return {"ok": False, "mensaje": error}

    # Bloqueo determinístico de marcas rechazadas por el cliente.
    if _brand_rejected_by_customer(cliente_id, producto):
        marca = producto.get("marca", "esa marca")
        return {
            "ok": False,
            "sku": sku,
            "mensaje": (
                f"No se creó la propuesta porque el cliente indicó que no quiere "
                f"productos de la marca {marca}."
            ),
        }
    ################
    if _is_infant_formula_product(producto) and reposicion_solicitada is not True:
        return {"ok": False, "mensaje": "La fórmula infantil solo puede reponerse si el cliente la solicitó explícitamente; no se ofrece como complemento ni sustituto."}
    
    
    with _LOCK:
        # Evitar proponer nuevamente un SKU que ya está en el carrito.
        carritos = _read_json(CART_FILE, {})
        items_carrito = carritos.get(cliente_id, [])

        existente = next(
            (item for item in items_carrito if str(item.get("sku")) == str(sku)),
            None,
        )

        if existente:
            return {
                "ok": False,
                "sku": sku,
                "cantidad_en_carrito": int(existente.get("cantidad", 0)),
                "mensaje": (
                    f"El producto {sku} ya está en el carrito. "
                    "No se creó una nueva propuesta."
                ),
            }

        # Reutilizar exclusivamente una propuesta pendiente del mismo
        # cliente, SKU y conversación. Las propuestas de otras conversaciones
        # no deben bloquear ni contaminar el flujo actual.
        propuestas = _read_json(PENDING_FILE, {})
        conversacion_actual = str(conversacion_id or "").strip()
        coincidencias = [
            (pid, p) for pid, p in propuestas.items()
            if str(p.get("cliente_id") or "").strip() == cliente_id
            and str(p.get("conversacion_id") or "").strip() == conversacion_actual
            and str(p.get("sku") or "").strip() == str(sku).strip()
            and p.get("estado") == "pendiente"
            and p.get("accion", "agregar") != "quitar"
        ]

        if len(coincidencias) > 1:
            return {
                "ok": False,
                "sku": sku,
                "mensaje": (
                    "Hay varias propuestas pendientes para este producto "
                    "en esta conversación; no se puede identificar cuál reutilizar."
                ),
            }

        if coincidencias:
            propuesta_existente_id, pendiente = coincidencias[0]

            nombre = next(
                (str(v) for k, v in producto.items()
                 if normalize_text(k) in {"nombre", "producto", "descripcion", "descripción"}),
                sku,
            )
            precio = next(
                (v for k, v in producto.items()
                 if normalize_text(k) in {"precio", "precio_venta"}),
                None,
            )
            return {
                "ok": True,
                "reutilizada": True,
                "propuesta_id": propuesta_existente_id,
                "conversacion_id": conversacion_actual,
                "sku": sku,
                "producto": nombre,
                "cantidad": int(pendiente.get("cantidad", cantidad)),
                "precio": precio,
                "estado": "pendiente_confirmacion",
                "mensaje": "Se recuperó la propuesta pendiente existente. El carrito aún no fue modificado.",
            }

        propuesta_id = str(uuid4())
        propuestas[propuesta_id] = {
            "cliente_id": cliente_id,
            "conversacion_id": str(conversacion_id or "").strip(),
            "sku": sku,
            "cantidad": cantidad,
            "estado": "pendiente",
        }
        _save_json(PENDING_FILE, propuestas)

    
    nombre = next((str(v) for k, v in producto.items() if normalize_text(k) in {"nombre", "producto", "descripcion", "descripción"}), sku)
    precio = next((v for k, v in producto.items() if normalize_text(k) in {"precio", "precio_venta"}), None)
    return {
        "ok": True,
        "propuesta_id": propuesta_id,
        "conversacion_id": str(conversacion_id).strip(),
        "sku": sku,
        "producto": nombre,
        "cantidad": cantidad,
        "precio": precio,
        "estado": "pendiente_confirmacion",
        "mensaje": "Propuesta creada. El carrito aún no fue modificado.",
    }


@mcp.tool()
def confirmar_propuesta_carrito(propuesta_id: str, confirmacion_explicita: bool = False, conversacion_id: str = '') -> dict:
    """Confirma una propuesta pendiente. El agente solo puede pasar true tras validar el mensaje literal del cliente."""
    if confirmacion_explicita is not True:
        return {"ok": False, "mensaje": "Falta confirmación explícita del cliente; el carrito no fue modificado."}
    with _LOCK:
        propuestas = _read_json(PENDING_FILE, {})
        propuesta = propuestas.get(propuesta_id)
        if not propuesta or propuesta.get("estado") != "pendiente":
            return {"ok": False, "mensaje": "La propuesta no existe o ya fue procesada."}
        if (
            not conversacion_id
            or str(propuesta.get("conversacion_id") or "").strip() != str(conversacion_id).strip()
        ):
            return {"ok": False, "mensaje": "La propuesta no pertenece a esta conversación. El carrito no fue modificado."}
        cliente_id, sku, cantidad = propuesta["cliente_id"], propuesta["sku"], int(propuesta["cantidad"])
        if not _conversation_belongs_to_customer(conversacion_id, cliente_id):
            return {"ok": False, "mensaje": "La conversación no corresponde al cliente. El carrito no fue modificado."}
        
        ##############
        producto, _, error = _validate_purchasable_product(sku, cantidad)
        if error:
            propuesta["estado"] = "rechazada_por_validacion"
            _save_json(PENDING_FILE, propuestas)
            return {"ok": False, "mensaje": error}

        # Volver a validar las restricciones antes de modificar el carrito.
        if _brand_rejected_by_customer(cliente_id, producto):
            propuesta["estado"] = "rechazada_por_restriccion"
            _save_json(PENDING_FILE, propuestas)
            return {
                "ok": False,
                "mensaje": (
                    "No se agregó el producto porque el cliente tiene registrada "
                    "una restricción para esta marca. El carrito no fue modificado."
                ),
            }

        ##################
        carritos = _read_json(CART_FILE, {})
        items = carritos.setdefault(cliente_id, [])
        existente = next((item for item in items if item["sku"] == sku), None)
        cantidad_total = cantidad + (int(existente["cantidad"]) if existente else 0)
        _, stock_row, error = _validate_purchasable_product(sku, cantidad_total)
        if error:
            return {"ok": False, "mensaje": error}
        if existente:
            existente["cantidad"] = cantidad_total
        else:
            items.append({"sku": sku, "cantidad": cantidad})
        _save_json(CART_FILE, carritos)
        propuesta["estado"] = "confirmada"
        _save_json(PENDING_FILE, propuestas)
        return {"ok": True, "cliente_id": cliente_id, "sku": sku, "cantidad_agregada": cantidad, "items": items, "mensaje": "Producto agregado al carrito tras confirmación explícita."}


@mcp.tool()
def proponer_quitar_producto_carrito(cliente_id: str, sku: str, conversacion_id: str = '') -> dict:
    """Crea una propuesta para quitar un producto; requiere confirmación posterior."""
    if not _customer_is_valid(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    if not _conversation_belongs_to_customer(conversacion_id, cliente_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente; no se creó la propuesta."}
    with _LOCK:
        carritos = _read_json(CART_FILE, {})
        if not any(item["sku"] == sku for item in carritos.get(cliente_id, [])):
            return {"ok": False, "mensaje": "Ese SKU no está en el carrito."}
        propuestas = _read_json(PENDING_FILE, {})
        pid = str(uuid4())
        propuestas[pid] = {"cliente_id": cliente_id, "conversacion_id": str(conversacion_id or "").strip(), "sku": sku, "cantidad": 0, "accion": "quitar", "estado": "pendiente"}
        _save_json(PENDING_FILE, propuestas)
    return {"ok": True, "propuesta_id": pid, "sku": sku, "accion": "quitar", "estado": "pendiente_confirmacion", "mensaje": "Propuesta de quitar creada; carrito sin cambios."}


@mcp.tool()
def confirmar_quitar_carrito(propuesta_id: str, confirmacion_explicita: bool = False, conversacion_id: str = '') -> dict:
    """Confirma quitar un artículo del carrito tras confirmación explícita."""
    if confirmacion_explicita is not True:
        return {"ok": False, "mensaje": "Falta confirmación explícita; el carrito no fue modificado."}
    with _LOCK:
        propuestas = _read_json(PENDING_FILE, {})
        p = propuestas.get(propuesta_id)
        if not p or p.get("estado") != "pendiente" or p.get("accion") != "quitar":
            return {"ok": False, "mensaje": "La propuesta no existe o ya fue procesada."}
        if (
            not conversacion_id
            or str(p.get("conversacion_id") or "").strip() != str(conversacion_id).strip()
        ):
            return {"ok": False, "mensaje": "La propuesta no pertenece a esta conversación. El carrito no fue modificado."}
        if not _conversation_belongs_to_customer(conversacion_id, p["cliente_id"]):
            return {"ok": False, "mensaje": "La conversación no corresponde al cliente. El carrito no fue modificado."}
        carritos = _read_json(CART_FILE, {})
        items = carritos.get(p["cliente_id"], [])
        nuevos = [item for item in items if item["sku"] != p["sku"]]
        if len(nuevos) == len(items):
            return {"ok": False, "mensaje": "El producto ya no está en el carrito."}
        carritos[p["cliente_id"]] = nuevos
        _save_json(CART_FILE, carritos)
        p["estado"] = "confirmada"
        _save_json(PENDING_FILE, propuestas)
        return {"ok": True, "items": nuevos, "mensaje": "Producto quitado tras confirmación explícita."}


@mcp.tool()
def obtener_memoria_cliente(cliente_id: str) -> dict:
    """Consulta preferencias, restricciones y estado de contacto guardados del cliente."""
    if not _customer_is_valid(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    with _LOCK:
        memoria = _read_json(MEMORY_FILE, {})
        return {"ok": True, "cliente_id": cliente_id, "memoria": memoria.get(cliente_id, {"preferencias": [], "restricciones": [], "no_contactar": False})}


@mcp.tool()
def guardar_preferencia_cliente(cliente_id: str, tipo: str, valor: str) -> dict:

    """
    Guarda información expresada explícitamente por el cliente en su memoria persistente.

    Tipos permitidos:
    - preferencia: gustos o características que el cliente busca en los productos.
    - restriccion: ingredientes, características o productos que el cliente
      quiere o necesita evitar.
    - no_contactar: solicitud explícita del cliente de no recibir más contactos
      de la farmacia.

    Parámetros:
    - cliente_id: identificador del cliente.
    - tipo: preferencia, restriccion o no_contactar.
    - valor: descripción de la preferencia o restricción expresada.
      Para no_contactar, puede enviarse una cadena vacía.
    """


    if not _customer_is_valid(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    tipo = normalize_text(tipo)
    if tipo not in {"preferencia", "restriccion", "no_contactar"}:
        return {"ok": False, "mensaje": "Tipo inválido. Usá preferencia, restriccion o no_contactar."}
    valor_limpio = str(valor).strip()
    if tipo != "no_contactar" and not valor_limpio:
        return {"ok": False, "mensaje": "La preferencia no puede estar vacía."}
    with _LOCK:
        memoria = _read_json(MEMORY_FILE, {})
        registro = memoria.setdefault(cliente_id, {"preferencias": [], "restricciones": [], "no_contactar": False})
        if tipo == "no_contactar":
            registro["no_contactar"] = True
        else:
            campo = "preferencias" if tipo == "preferencia" else "restricciones"
            if valor_limpio not in registro[campo]:
                registro[campo].append(valor_limpio)
        _save_json(MEMORY_FILE, memoria)
    return {"ok": True, "cliente_id": cliente_id, "memoria": registro, "mensaje": "Memoria guardada."}


if __name__ == "__main__":
    mcp.run(transport="stdio")