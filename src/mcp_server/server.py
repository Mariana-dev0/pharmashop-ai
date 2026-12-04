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
    calcular_complementos,
    buscar_sustitutos as calcular_sustitutos,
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


def cargar_csv(nombre: str) -> pd.DataFrame:
    ruta = DATA_DIR / nombre
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ruta}")
    return pd.read_csv(
        ruta,
        dtype={"cliente_id": str, "sku": str, "ticket_id": str},
    )


# Carga de datos
clientes = cargar_csv("clientes.csv")
catalogo = cargar_csv("catalogo.csv")
stock = cargar_csv("stock.csv")
lineas = cargar_csv("lineas.csv")
cronograma = cargar_csv("output/cronograma_contactos.csv")
ciclos = cargar_csv("output/ciclos_recompra.csv")


# Carga de parámetros
PARAMETROS_FILE = ROOT_DIR / "reglas" / "parametros.yaml"

with PARAMETROS_FILE.open(encoding="utf-8") as archivo:
    parametros = yaml.safe_load(archivo)

parametros_complementos = parametros["complementos"]
parametros_sustitutos = parametros["busqueda_de_sustitutos"]



# Carga de conversaciones
with CONVERSATIONS_FILE.open(encoding="utf-8") as archivo:
    conversaciones = json.load(archivo)


def _leer_json(ruta: Path, default):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if not ruta.exists():
        return default
    try:
        with ruta.open(encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        raise RuntimeError(f"No se pudo leer el archivo de estado: {ruta}")


def _guardar_json(ruta: Path, data):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(ruta.suffix + ".tmp")
    with temporal.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    temporal.replace(ruta)


def limpiar_valores(registro: dict) -> dict:
    resultado = {}
    for clave, valor in registro.items():
        if pd.isna(valor):
            resultado[clave] = None
        elif hasattr(valor, "item"):
            resultado[clave] = valor.item()
        else:
            resultado[clave] = valor
    return resultado


def obtener_registro(df: pd.DataFrame, columna: str, valor: str) -> dict | None:
    coincidencias = df[df[columna].astype(str).str.strip() == str(valor).strip()]
    if coincidencias.empty:
        return None
    return limpiar_valores(coincidencias.iloc[0].to_dict())


def separar_skus(valor: str) -> list[str]:
    return [s.strip() for s in str(valor).replace(";", ",").split(",") if s.strip()]


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto).lower().strip())
    return "".join(c for c in texto if not unicodedata.combining(c))


def _conversacion_pertenece_cliente(conversacion_id: str, cliente_id: str) -> bool:
    conversacion_id = str(conversacion_id or "").strip()
    cliente_id = str(cliente_id or "").strip()
    if not conversacion_id or not cliente_id:
        return False
    return any(
        str(c.get("conversacion_id", "")).strip() == conversacion_id
        and str(c.get("cliente_id", "")).strip() == cliente_id
        for c in conversaciones
    )


def _cliente_valido(cliente_id: str) -> bool:
    return obtener_registro(clientes, "cliente_id", cliente_id) is not None


def _campo_receta(producto: dict) -> bool:
    # Fail closed: solo permitir si el catálogo declara explícitamente que no requiere receta.
    for campo, valor in producto.items():
        if normalizar(campo) in {"bajo_receta", "requiere_receta", "receta"}:
            v = normalizar(valor)
            if v in {"no", "false", "0", "sin receta"}:
                return False
            if v in {"si", "true", "1", "bajo receta", "receta"}:
                return True
    return True




def _compactar_candidato(registro: dict) -> dict:
    """Conserva solo atributos útiles para decidir si un candidato es válido."""
    permitidos = {
        "sku", "sku_candidato", "nombre", "producto", "descripcion",
        "marca", "subcategoria", "categoria", "necesidad", "uso",
        "talle", "fps", "contenido", "contenido_ml", "contenido_g",
        "contenido_gr", "presentacion", "fragancia", "bajo_receta",
        "requiere_receta", "receta", "tipo_producto", "unidades",
        "stock", "stock_disponible", "unidades_disponibles", "precio", "precio_venta",
    }
    compacto = {}
    for clave, valor in registro.items():
        clave_norm = normalizar(clave).replace(" ", "_")
        if clave_norm in permitidos or clave_norm.startswith((
            "contenido_", "fps_", "talle_", "necesidad_", "fragancia_"
        )):
            compacto[clave] = valor
    return compacto


def _campo_formula_infantil(producto: dict) -> bool:
    texto = normalizar(" ".join(str(v) for v in producto.values() if v is not None))
    return any(t in texto for t in ("formula infantil", "leche maternizada", "formula para lactantes"))

def _marca_rechazada_por_cliente(cliente_id: str, producto: dict) -> bool:
    """
    Comprueba si la marca del producto está incluida en las restricciones
    explícitas guardadas para el cliente.
    """
    marca_producto = normalizar(producto.get("marca", "")).strip()

    # Si no podemos identificar la marca, no bloqueamos por marca.
    if not marca_producto:
        return False

    with _LOCK:
        memorias = _leer_json(MEMORY_FILE, {})
        memoria = memorias.get(
            str(cliente_id).strip(),
            {"preferencias": [], "restricciones": [], "no_contactar": False},
        )

    restricciones = memoria.get("restricciones", [])

    for restriccion in restricciones:
        texto = normalizar(restriccion).strip()

        # Reconoce restricciones explícitas del tipo:
        # "No quiere productos de la marca NATIVA".
        if "marca" in texto and marca_producto in texto:
            return True

        # También contempla una restricción que sea directamente el nombre
        # de la marca, por ejemplo: "NATIVA".
        if texto == marca_producto:
            return True

    return False

def _validar_producto_comprable(sku: str, cantidad: int) -> tuple[dict | None, dict | None, str | None]:
    if not isinstance(cantidad, int) or cantidad < 1 or cantidad > 20:
        return None, None, "La cantidad debe ser un entero entre 1 y 20."
    producto = obtener_registro(catalogo, "sku", sku)
    if producto is None:
        return None, None, f"No existe el SKU {sku} en el catálogo."
    if _campo_receta(producto):
        return None, None, "No puedo agregar productos que requieren receta al carrito."
    disponibilidad = obtener_registro(stock, "sku", sku)
    if disponibilidad is None:
        return None, None, "No hay información de stock para este producto."
    try:
        unidades = int(disponibilidad.get("unidades", 0))
    except (TypeError, ValueError):
        return None, None, "El stock informado no es válido."
    if unidades < cantidad:
        return None, None, f"Stock insuficiente: hay {unidades} unidades disponibles."
    return producto, disponibilidad, None


@mcp.tool()
def obtener_cliente(cliente_id: str) -> dict:
    """Obtiene los datos de un cliente a partir de su identificador."""
    cliente = obtener_registro(clientes, "cliente_id", cliente_id)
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
        for sku in separar_skus(contacto["skus"]):
            productos.append({"sku": sku, "producto": obtener_registro(catalogo, "sku", sku), "stock": obtener_registro(stock, "sku", sku)})
    return {"encontrado": True, "conversacion_id": conversacion_id, "cliente_id": cliente_id, "fecha": fecha, "motivo": contactos.iloc[0]["motivo"], "productos": productos}


@mcp.tool()
def consultar_producto(sku: str) -> dict:
    """Consulta la información de un producto del catálogo por SKU."""
    producto = obtener_registro(catalogo, "sku", sku)
    if producto is None:
        return {"encontrado": False, "mensaje": f"No existe el producto {sku}."}
    return {"encontrado": True, "producto": producto}


@mcp.tool()
def consultar_stock(sku: str) -> dict:
    """Consulta las unidades disponibles de un producto."""
    disponibilidad = obtener_registro(stock, "sku", sku)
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

    if not _cliente_valido(cliente_id):
        return json.dumps({
            "error": "Cliente inexistente o inválido."
        }, ensure_ascii=False)

    if obtener_registro(catalogo, "sku", sku_original) is None:
        return json.dumps({
            "error": "El producto original no existe en el catálogo."
        }, ensure_ascii=False)

    candidatos = calcular_complementos(
        compras=lineas,
        catalogo=catalogo,
        sku_original=sku_original,
        tickets_minimos=parametros_complementos["tickets_minimos"],
        max_candidatos=parametros_complementos["candidatos"],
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
        candidato = limpiar_valores(registro)
        sku_candidato = str(candidato.get("sku_candidato") or candidato.get("sku") or "").strip()
        fila_stock = obtener_registro(stock, "sku", sku_candidato) if sku_candidato else None
        if fila_stock is not None:
            candidato["unidades_disponibles"] = fila_stock.get("unidades")
        registros.append(_compactar_candidato(candidato))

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
    producto_original = obtener_registro(catalogo, "sku", sku_original)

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
            sku_original=sku_original,
            catalogo=catalogo,
            stock=stock,
            tolerancia_contenido=float(
                parametros_sustitutos["tolerancia_contenido"]
            ),
            precio_maximo_sobre=float(
                parametros_sustitutos["precio_maximo_sobre"]
            ),
        )

        # Preparar los candidatos.
        candidatos = [
            _compactar_candidato(limpiar_valores(registro))
            for registro in resultado.to_dict(orient="records")
        ]

        # Preparar también los atributos del producto original.
        original_compacto = _compactar_candidato(producto_original)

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
            "producto_original": _compactar_candidato(producto_original),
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
    tipo_decision = normalizar(tipo_decision)
    resultado = normalizar(resultado)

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

    if not _cliente_valido(cliente_id):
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
        if obtener_registro(catalogo, "sku", sku) is None:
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
        decisiones = _leer_json(DECISIONS_FILE, [])

        if not isinstance(decisiones, list):
            return {
                "ok": False,
                "mensaje": "El archivo de decisiones tiene un formato inválido.",
            }

        decisiones.append(registro)
        _guardar_json(DECISIONS_FILE, decisiones)

    return {
        "ok": True,
        "decision_id": registro["decision_id"],
        "mensaje": "Decisión registrada correctamente.",
    }


@mcp.tool()
def ver_carrito(cliente_id: str) -> dict:
    """Consulta el carrito persistente del cliente."""
    if not _cliente_valido(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    with _LOCK:
        carritos = _leer_json(CART_FILE, {})
        return {"ok": True, "cliente_id": cliente_id, "items": carritos.get(cliente_id, [])}


@mcp.tool()
def obtener_propuestas_pendientes(cliente_id: str, conversacion_id: str) -> dict:
    """Devuelve propuestas pendientes asociadas a un cliente y conversación."""
    if not _cliente_valido(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado.", "propuestas": []}
    conversacion_id = str(conversacion_id).strip()
    if not _conversacion_pertenece_cliente(conversacion_id, cliente_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente.", "propuestas": []}

    with _LOCK:
        propuestas = _leer_json(PENDING_FILE, {})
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
    if not _cliente_valido(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    if not _conversacion_pertenece_cliente(conversacion_id, cliente_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente; no se creó la propuesta."}
   
    ###############
    producto, _, error = _validar_producto_comprable(sku, cantidad)
    if error:
        return {"ok": False, "mensaje": error}

    # Bloqueo determinístico de marcas rechazadas por el cliente.
    if _marca_rechazada_por_cliente(cliente_id, producto):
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
    if _campo_formula_infantil(producto) and reposicion_solicitada is not True:
        return {"ok": False, "mensaje": "La fórmula infantil solo puede reponerse si el cliente la solicitó explícitamente; no se ofrece como complemento ni sustituto."}
    
    
    with _LOCK:
        # Evitar proponer nuevamente un SKU que ya está en el carrito.
        carritos = _leer_json(CART_FILE, {})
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
        propuestas = _leer_json(PENDING_FILE, {})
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
                 if normalizar(k) in {"nombre", "producto", "descripcion", "descripción"}),
                sku,
            )
            precio = next(
                (v for k, v in producto.items()
                 if normalizar(k) in {"precio", "precio_venta"}),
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
        _guardar_json(PENDING_FILE, propuestas)

    
    nombre = next((str(v) for k, v in producto.items() if normalizar(k) in {"nombre", "producto", "descripcion", "descripción"}), sku)
    precio = next((v for k, v in producto.items() if normalizar(k) in {"precio", "precio_venta"}), None)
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
        propuestas = _leer_json(PENDING_FILE, {})
        propuesta = propuestas.get(propuesta_id)
        if not propuesta or propuesta.get("estado") != "pendiente":
            return {"ok": False, "mensaje": "La propuesta no existe o ya fue procesada."}
        if (
            not conversacion_id
            or str(propuesta.get("conversacion_id") or "").strip() != str(conversacion_id).strip()
        ):
            return {"ok": False, "mensaje": "La propuesta no pertenece a esta conversación. El carrito no fue modificado."}
        cliente_id, sku, cantidad = propuesta["cliente_id"], propuesta["sku"], int(propuesta["cantidad"])
        if not _conversacion_pertenece_cliente(conversacion_id, cliente_id):
            return {"ok": False, "mensaje": "La conversación no corresponde al cliente. El carrito no fue modificado."}
        
        ##############
        producto, _, error = _validar_producto_comprable(sku, cantidad)
        if error:
            propuesta["estado"] = "rechazada_por_validacion"
            _guardar_json(PENDING_FILE, propuestas)
            return {"ok": False, "mensaje": error}

        # Volver a validar las restricciones antes de modificar el carrito.
        if _marca_rechazada_por_cliente(cliente_id, producto):
            propuesta["estado"] = "rechazada_por_restriccion"
            _guardar_json(PENDING_FILE, propuestas)
            return {
                "ok": False,
                "mensaje": (
                    "No se agregó el producto porque el cliente tiene registrada "
                    "una restricción para esta marca. El carrito no fue modificado."
                ),
            }

        ##################
        carritos = _leer_json(CART_FILE, {})
        items = carritos.setdefault(cliente_id, [])
        existente = next((item for item in items if item["sku"] == sku), None)
        cantidad_total = cantidad + (int(existente["cantidad"]) if existente else 0)
        _, stock_row, error = _validar_producto_comprable(sku, cantidad_total)
        if error:
            return {"ok": False, "mensaje": error}
        if existente:
            existente["cantidad"] = cantidad_total
        else:
            items.append({"sku": sku, "cantidad": cantidad})
        _guardar_json(CART_FILE, carritos)
        propuesta["estado"] = "confirmada"
        _guardar_json(PENDING_FILE, propuestas)
        return {"ok": True, "cliente_id": cliente_id, "sku": sku, "cantidad_agregada": cantidad, "items": items, "mensaje": "Producto agregado al carrito tras confirmación explícita."}


@mcp.tool()
def proponer_quitar_producto_carrito(cliente_id: str, sku: str, conversacion_id: str = '') -> dict:
    """Crea una propuesta para quitar un producto; requiere confirmación posterior."""
    if not _cliente_valido(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    if not _conversacion_pertenece_cliente(conversacion_id, cliente_id):
        return {"ok": False, "mensaje": "La conversación no corresponde al cliente; no se creó la propuesta."}
    with _LOCK:
        carritos = _leer_json(CART_FILE, {})
        if not any(item["sku"] == sku for item in carritos.get(cliente_id, [])):
            return {"ok": False, "mensaje": "Ese SKU no está en el carrito."}
        propuestas = _leer_json(PENDING_FILE, {})
        pid = str(uuid4())
        propuestas[pid] = {"cliente_id": cliente_id, "conversacion_id": str(conversacion_id or "").strip(), "sku": sku, "cantidad": 0, "accion": "quitar", "estado": "pendiente"}
        _guardar_json(PENDING_FILE, propuestas)
    return {"ok": True, "propuesta_id": pid, "sku": sku, "accion": "quitar", "estado": "pendiente_confirmacion", "mensaje": "Propuesta de quitar creada; carrito sin cambios."}


@mcp.tool()
def confirmar_quitar_carrito(propuesta_id: str, confirmacion_explicita: bool = False, conversacion_id: str = '') -> dict:
    """Confirma quitar un artículo del carrito tras confirmación explícita."""
    if confirmacion_explicita is not True:
        return {"ok": False, "mensaje": "Falta confirmación explícita; el carrito no fue modificado."}
    with _LOCK:
        propuestas = _leer_json(PENDING_FILE, {})
        p = propuestas.get(propuesta_id)
        if not p or p.get("estado") != "pendiente" or p.get("accion") != "quitar":
            return {"ok": False, "mensaje": "La propuesta no existe o ya fue procesada."}
        if (
            not conversacion_id
            or str(p.get("conversacion_id") or "").strip() != str(conversacion_id).strip()
        ):
            return {"ok": False, "mensaje": "La propuesta no pertenece a esta conversación. El carrito no fue modificado."}
        if not _conversacion_pertenece_cliente(conversacion_id, p["cliente_id"]):
            return {"ok": False, "mensaje": "La conversación no corresponde al cliente. El carrito no fue modificado."}
        carritos = _leer_json(CART_FILE, {})
        items = carritos.get(p["cliente_id"], [])
        nuevos = [item for item in items if item["sku"] != p["sku"]]
        if len(nuevos) == len(items):
            return {"ok": False, "mensaje": "El producto ya no está en el carrito."}
        carritos[p["cliente_id"]] = nuevos
        _guardar_json(CART_FILE, carritos)
        p["estado"] = "confirmada"
        _guardar_json(PENDING_FILE, propuestas)
        return {"ok": True, "items": nuevos, "mensaje": "Producto quitado tras confirmación explícita."}


@mcp.tool()
def obtener_memoria_cliente(cliente_id: str) -> dict:
    """Consulta preferencias, restricciones y estado de contacto guardados del cliente."""
    if not _cliente_valido(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    with _LOCK:
        memoria = _leer_json(MEMORY_FILE, {})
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


    if not _cliente_valido(cliente_id):
        return {"ok": False, "mensaje": "Cliente no encontrado."}
    tipo = normalizar(tipo)
    if tipo not in {"preferencia", "restriccion", "no_contactar"}:
        return {"ok": False, "mensaje": "Tipo inválido. Usá preferencia, restriccion o no_contactar."}
    valor_limpio = str(valor).strip()
    if tipo != "no_contactar" and not valor_limpio:
        return {"ok": False, "mensaje": "La preferencia no puede estar vacía."}
    with _LOCK:
        memoria = _leer_json(MEMORY_FILE, {})
        registro = memoria.setdefault(cliente_id, {"preferencias": [], "restricciones": [], "no_contactar": False})
        if tipo == "no_contactar":
            registro["no_contactar"] = True
        else:
            campo = "preferencias" if tipo == "preferencia" else "restricciones"
            if valor_limpio not in registro[campo]:
                registro[campo].append(valor_limpio)
        _guardar_json(MEMORY_FILE, memoria)
    return {"ok": True, "cliente_id": cliente_id, "memoria": registro, "mensaje": "Memoria guardada."}


if __name__ == "__main__":
    mcp.run(transport="stdio")