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
def get_customer(customer_id: str) -> dict:
    """Gets a customer's data from their identifier."""
    customer = get_record(clientes, "cliente_id", customer_id)
    if customer is None:
        return {"encontrado": False, "mensaje": f"No existe el cliente {customer_id}."}
    return {"encontrado": True, "cliente": customer}


@mcp.tool()
def get_contact(conversation_id: str) -> dict:
    """Gets the scheduled contact and the proposed products for the conversation."""
    conversation = next((c for c in conversaciones if c["conversacion_id"] == conversation_id), None)
    if conversation is None:
        return {"encontrado": False, "mensaje": f"No existe la conversación {conversation_id}."}
    customer_id, contact_date = conversation["cliente_id"], conversation["fecha"]
    contacts = cronograma[(cronograma["cliente_id"].astype(str) == customer_id) & (cronograma["fecha"].astype(str).str[:10] == contact_date)]
    if contacts.empty:
        return {"encontrado": False, "mensaje": f"No se encontró contacto programado para {customer_id} el {contact_date}."}
    products = []
    for _, contact in contacts.iterrows():
        for sku in split_skus(contact["skus"]):
            products.append({"sku": sku, "producto": get_record(catalogo, "sku", sku), "stock": get_record(stock, "sku", sku)})
    return {"encontrado": True, "conversacion_id": conversation_id, "cliente_id": customer_id, "fecha": contact_date, "motivo": contacts.iloc[0]["motivo"], "productos": products}


@mcp.tool()
def get_product(sku: str) -> dict:
    """Looks up a catalog product's information by SKU."""
    product = get_record(catalogo, "sku", sku)
    if product is None:
        return {"encontrado": False, "mensaje": f"No existe el producto {sku}."}
    return {"encontrado": True, "producto": product}


@mcp.tool()
def get_stock(sku: str) -> dict:
    """Looks up a product's available units."""
    availability = get_record(stock, "sku", sku)
    if availability is None:
        return {"encontrado": False, "mensaje": f"No hay información de stock para {sku}."}
    try:
        units = int(availability["unidades"])
    except (KeyError, TypeError, ValueError):
        return {"encontrado": False, "mensaje": "El dato de stock no es válido."}
    return {"encontrado": True, "sku": sku, "unidades_disponibles": units}


@mcp.tool()
def find_complement_candidates(customer_id: str, original_sku: str) -> str:
    """Finds complement candidates and excludes subcategories the customer already usually buys."""

    customer_id = str(customer_id).strip()
    original_sku = str(original_sku).strip()

    if not _customer_is_valid(customer_id):
        return json.dumps({
            "error": "Cliente inexistente o inválido."
        }, ensure_ascii=False)

    if get_record(catalogo, "sku", original_sku) is None:
        return json.dumps({
            "error": "El producto original no existe en el catálogo."
        }, ensure_ascii=False)

    candidates = calculate_complements(
        purchases=lineas,
        catalog=catalogo,
        original_sku=original_sku,
        min_tickets=parametros_complementos["tickets_minimos"],
        max_candidates=parametros_complementos["candidatos"],
    )

    if candidates.empty:
        return json.dumps({
            "mensaje": "No se encontraron complementos candidatos.",
            "candidatos": [],
        }, ensure_ascii=False)

    # SKUs of products the customer usually buys.
    customer_cycles = ciclos[
        ciclos["cliente_id"].astype(str) == customer_id
    ]

    usual_skus = set(
        customer_cycles["sku"].astype(str)
    )

    # Subcategories for those SKUs.
    usual_subcategories = set(
        catalogo[
            catalogo["sku"].astype(str).isin(usual_skus)
        ]["subcategoria"].dropna()
    )

    # Exclude candidates from subcategories the customer already buys.
    candidates = candidates[
        ~candidates["subcategoria"].isin(usual_subcategories)
    ].copy()

    candidate_rows = []
    for raw_candidate in candidates.to_dict(orient="records"):
        candidate = clean_values(raw_candidate)
        candidate_sku = str(candidate.get("sku_candidato") or candidate.get("sku") or "").strip()
        stock_row = get_record(stock, "sku", candidate_sku) if candidate_sku else None
        if stock_row is not None:
            candidate["unidades_disponibles"] = stock_row.get("unidades")
        candidate_rows.append(_compact_candidate(candidate))

    return json.dumps({
        "mensaje": (
            "Candidatos complementarios calculados. "
            "Verificá stock, carrito, preferencias y reglas de la casa "
            "antes de recomendar."
        ),
        "candidatos": candidate_rows,
    }, ensure_ascii=False)




#####################################

@mcp.tool()
def find_substitute_candidates(original_sku: str) -> dict:
    """
    Finds substitutes that are technically possible for a product.

    Returns the original product's data and the candidates
    so the agent can validate `necesidad`, `talle` (diaper size), and FPS.
    """
    original_sku = str(original_sku).strip()

    # Retrieve the full original product.
    original_product = get_record(catalogo, "sku", original_sku)

    if original_product is None:
        return {
            "encontrado": False,
            "sku_original": original_sku,
            "producto_original": None,
            "candidatos": [],
            "mensaje": f"No existe el producto {original_sku} en el catálogo.",
        }

    try:
        result = calcular_sustitutos(
            original_sku=original_sku,
            catalog=catalogo,
            stock=stock,
            content_tolerance=float(
                parametros_sustitutos["tolerancia_contenido"]
            ),
            max_price_over=float(
                parametros_sustitutos["precio_maximo_sobre"]
            ),
        )

        # Prepare the candidates.
        candidates = [
            _compact_candidate(clean_values(raw_candidate))
            for raw_candidate in result.to_dict(orient="records")
        ]

        # Also prepare the attributes of the original product.
        original_compact = _compact_candidate(original_product)

        ################
        # Diagnostic: original product.
        print("\n[DIAGNÓSTICO PRODUCTO ORIGINAL]", file=sys.stderr)
        print(
            json.dumps(original_compact, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        print("================================\n", file=sys.stderr)

        ################
        response = {
            "encontrado": True,
            "sku_original": original_sku,
            "producto_original": original_compact,
            "cantidad_candidatos": len(candidates),
            "candidatos": candidates,
            "mensaje": (
                "Se incluyen los datos del producto original y los candidatos. "
                "El agente debe comparar la necesidad del candidato con la del "
                "original y validar talle, FPS y preferencias del cliente, "
                "según corresponda."
                if candidates
                else "No se encontraron sustitutos que cumplan los criterios."
            ),
        }


        # Diagnostic: full response of find_substitute_candidates.
        print("\n[RESPUESTA COMPLETA DE BUSCAR_SUSTITUTOS]", file=sys.stderr)
        print(
            json.dumps(response, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        print("==========================================\n", file=sys.stderr)


        return response
        ################
 

    except (KeyError, TypeError, ValueError) as error:
        return {
            "encontrado": False,
            "sku_original": original_sku,
            "producto_original": _compact_candidate(original_product),
            "candidatos": [],
            "mensaje": f"No se pudieron calcular los sustitutos: {error}",
        }
#####################################

@mcp.tool()
def record_decision(
    conversation_id: str,
    customer_id: str,
    decision_type: str,
    outcome: str,
    applied_rules: list[str],
    original_sku: str = "",
    evaluated_candidates: list[str] = None,
    chosen_sku: str = "",
    criteria: list[str] = None,
    customer_explanation: str = "",
) -> dict:
    """
    Records a decision made by the agent during a conversation.

    Decision types:
    - reposicion
    - sustituto
    - complemento
    - derivacion
    - sin_oferta

    Results:
    - recomendado
    - sin_candidato_valido
    - derivado

    The chosen SKU, when one exists, must belong to the evaluated
    candidates, except in a replenishment.
    """

    conversation_id = str(conversation_id).strip()
    customer_id = str(customer_id).strip()
    decision_type = normalize_text(decision_type)
    outcome = normalize_text(outcome)

    original_sku = str(original_sku or "").strip()
    chosen_sku = str(chosen_sku or "").strip()
    customer_explanation = str(customer_explanation or "").strip()

    evaluated_candidates = [
        str(sku).strip()
        for sku in (evaluated_candidates or [])
        if str(sku).strip()
    ]

    criteria = [
        str(criterion).strip()
        for criterion in (criteria or [])
        if str(criterion).strip()
    ]

    applied_rules = [
        str(rule).strip()
        for rule in (applied_rules or [])
        if str(rule).strip()
    ]

    # Validate that the conversation exists and belongs to the customer.
    conversation = next(
        (
            c for c in conversaciones
            if str(c.get("conversacion_id")) == conversation_id
        ),
        None,
    )

    if conversation is None:
        return {
            "ok": False,
            "mensaje": "La conversación no existe.",
        }

    if str(conversation.get("cliente_id")) != customer_id:
        return {
            "ok": False,
            "mensaje": "La conversación no corresponde al cliente indicado.",
        }

    if not _customer_is_valid(customer_id):
        return {
            "ok": False,
            "mensaje": "Cliente inexistente o inválido.",
        }

    # Validate decision type.
    if decision_type not in TIPOS_DECISION:
        return {
            "ok": False,
            "mensaje": f"Tipo de decisión inválido: {decision_type}.",
        }

    # Validate result.
    if outcome not in RESULTADOS_DECISION:
        return {
            "ok": False,
            "mensaje": f"Resultado inválido: {outcome}.",
        }

    # Validate rule identifiers.
    unknown_rules = set(applied_rules) - REGLAS_VALIDAS

    if unknown_rules:
        return {
            "ok": False,
            "mensaje": (
                "Se incluyeron identificadores de reglas desconocidos: "
                f"{sorted(unknown_rules)}"
            ),
        }

    if not applied_rules:
        return {
            "ok": False,
            "mensaje": "Debe indicarse al menos una regla aplicada.",
        }

    # Validate that recommendation decisions have a product.
    if outcome == "recomendado" and not chosen_sku:
        return {
            "ok": False,
            "mensaje": "Una decisión recomendada debe indicar el SKU elegido.",
        }

    # The recommended product must belong to the evaluated candidates.
    # Replenishing the original product is the exception.
    if (
        outcome == "recomendado"
        and decision_type in {"sustituto", "complemento"}
        and chosen_sku not in evaluated_candidates
    ):
        return {
            "ok": False,
            "mensaje": (
                "El SKU elegido no pertenece a la lista de candidatos evaluados."
            ),
        }

    # Verify that the registered SKUs exist in the catalog.
    skus_to_validate = (
        evaluated_candidates
        + ([original_sku] if original_sku else [])
        + ([chosen_sku] if chosen_sku else [])
    )

    for sku in set(skus_to_validate):
        if get_record(catalogo, "sku", sku) is None:
            return {
                "ok": False,
                "mensaje": f"El SKU {sku} no existe en el catálogo.",
            }

    from datetime import datetime

    decision = {
        "decision_id": str(uuid4()),
        "conversacion_id": conversation_id,
        "cliente_id": customer_id,
        "fecha_hora": datetime.now().astimezone().isoformat(),
        "tipo_decision": decision_type,
        "resultado": outcome,
        "sku_original": original_sku or None,
        "candidatos_evaluados": evaluated_candidates,
        "sku_elegido": chosen_sku or None,
        "criterios": criteria,
        "reglas_aplicadas": applied_rules,
        "explicacion_cliente": customer_explanation,
    }

    with _LOCK:
        decisions = _read_json(DECISIONS_FILE, [])

        if not isinstance(decisions, list):
            return {
                "ok": False,
                "mensaje": "El archivo de decisiones tiene un formato inválido.",
            }

        decisions.append(decision)
        _save_json(DECISIONS_FILE, decisions)

    return {
        "ok": True,
        "decision_id": decision["decision_id"],
        "mensaje": "Decisión registrada correctamente.",
    }


@mcp.tool()
def view_cart(customer_id: str) -> dict:
    """Looks up the customer's persistent cart."""
    if not _customer_is_valid(customer_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    with _LOCK:
        carts = _read_json(CART_FILE, {})
        return {"ok": True, "cliente_id": customer_id, "items": carts.get(customer_id, [])}


@mcp.tool()
def get_pending_proposals(customer_id: str, conversation_id: str) -> dict:
    """Returns pending proposals associated with a customer and conversation."""
    if not _customer_is_valid(customer_id):
        return {"ok": False, "mensaje": "Cliente no encontrado.", "propuestas": []}
    conversation_id = str(conversation_id).strip()
    if not _conversation_belongs_to_customer(conversation_id, customer_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente.", "propuestas": []}

    with _LOCK:
        proposals = _read_json(PENDING_FILE, {})
        result = []
        for proposal_id, proposal in proposals.items():
            if (
                proposal.get("cliente_id") == customer_id
                and str(proposal.get("conversacion_id") or "").strip() == conversation_id
                and proposal.get("estado") == "pendiente"
            ):
                result.append({
                    "propuesta_id": proposal_id,
                    "sku": str(proposal.get("sku", "")),
                    "cantidad": int(proposal.get("cantidad", 0)),
                    "accion": proposal.get("accion", "agregar"),
                    "estado": "pendiente",
                })

    return {
        "ok": True,
        "cliente_id": customer_id,
        "conversacion_id": conversation_id,
        "propuestas": result,
    }


@mcp.tool()
def propose_cart_item(customer_id: str, sku: str, quantity: int = 1, replenishment_requested: bool = False, conversation_id: str = '') -> dict:
    """Prepares a proposal to add a product; does not modify the cart until explicit confirmation."""
    if not _customer_is_valid(customer_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    if not _conversation_belongs_to_customer(conversation_id, customer_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente; no se creó la propuesta."}
   
    ###############
    product, _, error = _validate_purchasable_product(sku, quantity)
    if error:
        return {"ok": False, "mensaje": error}

    # Deterministic block of brands rejected by the customer.
    if _brand_rejected_by_customer(customer_id, product):
        brand = product.get("marca", "esa marca")
        return {
            "ok": False,
            "sku": sku,
            "mensaje": (
                f"No se creó la propuesta porque el cliente indicó que no quiere "
                f"productos de la marca {brand}."
            ),
        }
    ################
    if _is_infant_formula_product(product) and replenishment_requested is not True:
        return {"ok": False, "mensaje": "La fórmula infantil solo puede reponerse si el cliente la solicitó explícitamente; no se ofrece como complemento ni sustituto."}
    
    
    with _LOCK:
        # Avoid proposing again a SKU that is already in the cart.
        carts = _read_json(CART_FILE, {})
        cart_items = carts.get(customer_id, [])

        existing = next(
            (item for item in cart_items if str(item.get("sku")) == str(sku)),
            None,
        )

        if existing:
            return {
                "ok": False,
                "sku": sku,
                "cantidad_en_carrito": int(existing.get("cantidad", 0)),
                "mensaje": (
                    f"El producto {sku} ya está en el carrito. "
                    "No se creó una nueva propuesta."
                ),
            }

        # Reuse exclusively a pending proposal from the same
        # customer, SKU and conversation. Proposals from other conversations
        # must neither block nor contaminate the current flow.
        proposals = _read_json(PENDING_FILE, {})
        current_conversation = str(conversation_id or "").strip()
        matches = [
            (pid, p) for pid, p in proposals.items()
            if str(p.get("cliente_id") or "").strip() == customer_id
            and str(p.get("conversacion_id") or "").strip() == current_conversation
            and str(p.get("sku") or "").strip() == str(sku).strip()
            and p.get("estado") == "pendiente"
            and p.get("accion", "agregar") != "quitar"
        ]

        if len(matches) > 1:
            return {
                "ok": False,
                "sku": sku,
                "mensaje": (
                    "Hay varias propuestas pendientes para este producto "
                    "en esta conversación; no se puede identificar cuál reutilizar."
                ),
            }

        if matches:
            existing_proposal_id, pending = matches[0]

            name = next(
                (str(v) for k, v in product.items()
                 if normalize_text(k) in {"nombre", "producto", "descripcion", "descripción"}),
                sku,
            )
            price = next(
                (v for k, v in product.items()
                 if normalize_text(k) in {"precio", "precio_venta"}),
                None,
            )
            return {
                "ok": True,
                "reutilizada": True,
                "propuesta_id": existing_proposal_id,
                "conversacion_id": current_conversation,
                "sku": sku,
                "producto": name,
                "cantidad": int(pending.get("cantidad", quantity)),
                "precio": price,
                "estado": "pendiente_confirmacion",
                "mensaje": "Se recuperó la propuesta pendiente existente. El carrito aún no fue modificado.",
            }

        proposal_id = str(uuid4())
        proposals[proposal_id] = {
            "cliente_id": customer_id,
            "conversacion_id": str(conversation_id or "").strip(),
            "sku": sku,
            "cantidad": quantity,
            "estado": "pendiente",
        }
        _save_json(PENDING_FILE, proposals)


    name = next((str(v) for k, v in product.items() if normalize_text(k) in {"nombre", "producto", "descripcion", "descripción"}), sku)
    price = next((v for k, v in product.items() if normalize_text(k) in {"precio", "precio_venta"}), None)
    return {
        "ok": True,
        "propuesta_id": proposal_id,
        "conversacion_id": str(conversation_id).strip(),
        "sku": sku,
        "producto": name,
        "cantidad": quantity,
        "precio": price,
        "estado": "pendiente_confirmacion",
        "mensaje": "Propuesta creada. El carrito aún no fue modificado.",
    }


@mcp.tool()
def confirm_cart_proposal(proposal_id: str, explicit_confirmation: bool = False, conversation_id: str = '') -> dict:
    """Confirms a pending proposal. The agent may only pass true after validating the customer's literal message."""
    if explicit_confirmation is not True:
        return {"ok": False, "mensaje": "Falta confirmación explícita del cliente; el carrito no fue modificado."}
    with _LOCK:
        proposals = _read_json(PENDING_FILE, {})
        proposal = proposals.get(proposal_id)
        if not proposal or proposal.get("estado") != "pendiente":
            return {"ok": False, "mensaje": "La propuesta no existe o ya fue procesada."}
        if (
            not conversation_id
            or str(proposal.get("conversacion_id") or "").strip() != str(conversation_id).strip()
        ):
            return {"ok": False, "mensaje": "La propuesta no pertenece a esta conversación. El carrito no fue modificado."}
        customer_id, sku, quantity = proposal["cliente_id"], proposal["sku"], int(proposal["cantidad"])
        if not _conversation_belongs_to_customer(conversation_id, customer_id):
            return {"ok": False, "mensaje": "La conversación no corresponde al cliente. El carrito no fue modificado."}
        
        ##############
        product, _, error = _validate_purchasable_product(sku, quantity)
        if error:
            proposal["estado"] = "rechazada_por_validacion"
            _save_json(PENDING_FILE, proposals)
            return {"ok": False, "mensaje": error}

        # Validate the restrictions again before modifying the cart.
        if _brand_rejected_by_customer(customer_id, product):
            proposal["estado"] = "rechazada_por_restriccion"
            _save_json(PENDING_FILE, proposals)
            return {
                "ok": False,
                "mensaje": (
                    "No se agregó el producto porque el cliente tiene registrada "
                    "una restricción para esta marca. El carrito no fue modificado."
                ),
            }

        ##################
        carts = _read_json(CART_FILE, {})
        items = carts.setdefault(customer_id, [])
        existing = next((item for item in items if item["sku"] == sku), None)
        total_quantity = quantity + (int(existing["cantidad"]) if existing else 0)
        _, stock_row, error = _validate_purchasable_product(sku, total_quantity)
        if error:
            return {"ok": False, "mensaje": error}
        if existing:
            existing["cantidad"] = total_quantity
        else:
            items.append({"sku": sku, "cantidad": quantity})
        _save_json(CART_FILE, carts)
        proposal["estado"] = "confirmada"
        _save_json(PENDING_FILE, proposals)
        return {"ok": True, "cliente_id": customer_id, "sku": sku, "cantidad_agregada": quantity, "items": items, "mensaje": "Producto agregado al carrito tras confirmación explícita."}


@mcp.tool()
def propose_cart_removal(customer_id: str, sku: str, conversation_id: str = '') -> dict:
    """Creates a proposal to remove a product; requires later confirmation."""
    if not _customer_is_valid(customer_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    if not _conversation_belongs_to_customer(conversation_id, customer_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente; no se creó la propuesta."}
    with _LOCK:
        carts = _read_json(CART_FILE, {})
        if not any(item["sku"] == sku for item in carts.get(customer_id, [])):
            return {"ok": False, "mensaje": "Ese SKU no está en el carrito."}
        proposals = _read_json(PENDING_FILE, {})
        pid = str(uuid4())
        proposals[pid] = {"cliente_id": customer_id, "conversacion_id": str(conversation_id or "").strip(), "sku": sku, "cantidad": 0, "accion": "quitar", "estado": "pendiente"}
        _save_json(PENDING_FILE, proposals)
    return {"ok": True, "propuesta_id": pid, "sku": sku, "accion": "quitar", "estado": "pendiente_confirmacion", "mensaje": "Propuesta de quitar creada; carrito sin cambios."}


@mcp.tool()
def confirm_cart_removal(proposal_id: str, explicit_confirmation: bool = False, conversation_id: str = '') -> dict:
    """Confirms removing an item from the cart after explicit confirmation."""
    if explicit_confirmation is not True:
        return {"ok": False, "mensaje": "Falta confirmación explícita; el carrito no fue modificado."}
    with _LOCK:
        proposals = _read_json(PENDING_FILE, {})
        p = proposals.get(proposal_id)
        if not p or p.get("estado") != "pendiente" or p.get("accion") != "quitar":
            return {"ok": False, "mensaje": "La propuesta no existe o ya fue procesada."}
        if (
            not conversation_id
            or str(p.get("conversacion_id") or "").strip() != str(conversation_id).strip()
        ):
            return {"ok": False, "mensaje": "La propuesta no pertenece a esta conversación. El carrito no fue modificado."}
        if not _conversation_belongs_to_customer(conversation_id, p["cliente_id"]):
            return {"ok": False, "mensaje": "La conversación no corresponde al cliente. El carrito no fue modificado."}
        carts = _read_json(CART_FILE, {})
        items = carts.get(p["cliente_id"], [])
        remaining = [item for item in items if item["sku"] != p["sku"]]
        if len(remaining) == len(items):
            return {"ok": False, "mensaje": "El producto ya no está en el carrito."}
        carts[p["cliente_id"]] = remaining
        _save_json(CART_FILE, carts)
        p["estado"] = "confirmada"
        _save_json(PENDING_FILE, proposals)
        return {"ok": True, "items": remaining, "mensaje": "Producto quitado tras confirmación explícita."}


@mcp.tool()
def get_customer_memory(customer_id: str) -> dict:
    """Looks up the customer's saved preferences, restrictions, and contact status."""
    if not _customer_is_valid(customer_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    with _LOCK:
        memory = _read_json(MEMORY_FILE, {})
        return {"ok": True, "cliente_id": customer_id, "memoria": memory.get(customer_id, {"preferencias": [], "restricciones": [], "no_contactar": False})}


@mcp.tool()
def save_customer_preference(customer_id: str, preference_type: str, preference_value: str) -> dict:

    """
    Saves information the customer explicitly expressed in their persistent memory.

    Allowed types:
    - preferencia: tastes or characteristics the customer looks for in products.
    - restriccion: ingredients, characteristics, or products the customer
      wants or needs to avoid.
    - no_contactar: explicit request from the customer not to receive
      any further contacts from the pharmacy.

    Parameters:
    - customer_id: identifier of the customer.
    - preference_type: preferencia, restriccion or no_contactar.
    - preference_value: description of the expressed preference or restriction.
      For no_contactar, an empty string may be sent.
    """


    if not _customer_is_valid(customer_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    preference_type = normalize_text(preference_type)
    if preference_type not in {"preferencia", "restriccion", "no_contactar"}:
        return {"ok": False, "mensaje": "Tipo inválido. Usá preferencia, restriccion o no_contactar."}
    clean_value = str(preference_value).strip()
    if preference_type != "no_contactar" and not clean_value:
        return {"ok": False, "mensaje": "La preferencia no puede estar vacía."}
    with _LOCK:
        memory = _read_json(MEMORY_FILE, {})
        record = memory.setdefault(customer_id, {"preferencias": [], "restricciones": [], "no_contactar": False})
        if preference_type == "no_contactar":
            record["no_contactar"] = True
        else:
            field = "preferencias" if preference_type == "preferencia" else "restricciones"
            if clean_value not in record[field]:
                record[field].append(clean_value)
        _save_json(MEMORY_FILE, memory)
    return {"ok": True, "cliente_id": customer_id, "memoria": record, "mensaje": "Memoria guardada."}


if __name__ == "__main__":
    mcp.run(transport="stdio")