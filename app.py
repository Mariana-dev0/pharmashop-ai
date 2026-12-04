from __future__ import annotations

import io
import json
import sys
import html
from contextlib import redirect_stdout
from pathlib import Path

import anyio
import streamlit as st
from mcp import Client

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent import agente


st.set_page_config(page_title="Personal Shopper", page_icon="🛍️", layout="wide")
st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
    [data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.65rem;
        border: 1px solid rgba(120, 130, 150, 0.16);
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: rgba(30, 150, 110, 0.07);
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: rgba(80, 120, 220, 0.07);
    }
    div[data-testid="stTabs"] button {font-weight: 600;}
    .status-pill {
        display: inline-block; padding: 0.25rem 0.65rem; border-radius: 999px;
        font-size: 0.8rem; font-weight: 650; background: #e8f5ee; color: #17643d;
    }
    .status-off {background: #f0f1f3; color: #555b66;}
    .section-note {color: #687080; font-size: 0.88rem;}
</style>
""", unsafe_allow_html=True)
st.title("🛍️ Personal Shopper")
st.caption("Asistente personal de compras · Demo interactiva de farmacia")


def cargar_conversaciones() -> list[dict]:
    ruta = ROOT_DIR / "conversaciones" / "conversaciones.json"
    if not ruta.exists():
        return []
    with ruta.open(encoding="utf-8") as archivo:
        datos = json.load(archivo)
    if isinstance(datos, dict):
        datos = datos.get("conversaciones", [])
    if not isinstance(datos, list):
        return []
    return [x for x in datos if isinstance(x, dict) and x.get("conversacion_id")]


def leer_json_seguro(ruta: Path, valor_por_defecto):
    try:
        if not ruta.exists():
            return valor_por_defecto
        with ruta.open(encoding="utf-8") as archivo:
            return json.load(archivo)
    except (OSError, json.JSONDecodeError):
        return valor_por_defecto


def cargar_memoria_cliente(cliente_id: str) -> dict:
    memorias = leer_json_seguro(ROOT_DIR / "conversaciones" / "memoria_clientes.json", {})
    if not isinstance(memorias, dict):
        return {}
    memoria = memorias.get(str(cliente_id), {})
    return memoria if isinstance(memoria, dict) else {}


def cargar_decisiones(cliente_id: str, conversacion_id: str) -> list[dict]:
    decisiones = leer_json_seguro(ROOT_DIR / "conversaciones" / "decisiones.json", [])
    if not isinstance(decisiones, list):
        return []
    return [
        decision for decision in decisiones
        if isinstance(decision, dict)
        and str(decision.get("cliente_id", "")) == str(cliente_id)
        and str(decision.get("conversacion_id", "")) == str(conversacion_id)
    ]


def ejecutar_turno(mensaje: str | None, conversacion_id: str) -> tuple[str, str]:
    salida = io.StringIO()
    try:
        with redirect_stdout(salida):
            respuesta = anyio.run(agente.responder, mensaje, conversacion_id)
        error = ""
    except Exception as exc:
        respuesta = "No se pudo procesar el turno. Revisá el detalle de actividad."
        error = f"{type(exc).__name__}: {exc}"
    return str(respuesta), salida.getvalue() + (f"\\n[ERROR FRONTEND] {error}" if error else "")


async def consultar_carrito_async(cliente_id: str) -> str:
    parametros = agente.crear_parametros_servidor()
    async with Client(parametros) as cliente_mcp:
        resultado = await cliente_mcp.call_tool("ver_carrito", {"cliente_id": cliente_id})
        return agente.resultado_mcp_a_texto(resultado)


def consultar_carrito(cliente_id: str) -> dict | str:
    try:
        texto = anyio.run(consultar_carrito_async, cliente_id)
        try:
            return json.loads(texto)
        except json.JSONDecodeError:
            return texto
    except Exception as exc:
        return {"error": f"No se pudo consultar el carrito: {exc}"}


def carrito_verificado_en_turno(conversacion_id: str):
    """Devuelve el carrito que el agente ya consultó en el turno actual."""
    sesion = agente.SESIONES.get(conversacion_id, {})
    datos_lectura = sesion.get("datos_lectura", {})
    return datos_lectura.get("carrito") if isinstance(datos_lectura, dict) else None


def agregar_actividad(texto: str) -> None:
    patrones = (
        "[PRINCIPAL]", "[AUXILIAR]", "[MCP TOOL CALL]", "[MCP TOOL RESULT]",
        "[API usage]", "[PROPUESTA PENDIENTE]", "[ERROR", "[ADVERTENCIA]",
    )
    eventos = [
        linea.strip() for linea in texto.splitlines()
        if any(patron in linea for patron in patrones)
    ]
    st.session_state.actividad.extend(eventos)
    st.session_state.actividad = st.session_state.actividad[-100:]


def reiniciar_estado_visual(conversacion_id: str) -> None:
    st.session_state.conversacion_id = conversacion_id
    st.session_state.conversacion_activa = False
    st.session_state.historial = []
    st.session_state.actividad = []
    st.session_state.cliente_id = None
    st.session_state.contexto_contacto = {}
    st.session_state.pop("carrito_actual", None)


for clave, valor in {
    "conversacion_id": None, "conversacion_activa": False,
    "historial": [], "actividad": [], "cliente_id": None,
    "contexto_contacto": {}, "carrito_actual": None,
}.items():
    if clave not in st.session_state:
        st.session_state[clave] = valor


with st.sidebar:
    st.header("Conversación")
    conversaciones = cargar_conversaciones()

    if conversaciones:
        opciones = {}
        for fila in conversaciones:
            cid = str(fila.get("conversacion_id", "")).strip()
            cliente = str(fila.get("cliente_id", "Cliente sin identificar"))
            fecha = str(fila.get("fecha", ""))
            opciones[f"{cid} · {cliente} · {fecha}"] = fila
        etiqueta = st.selectbox("Seleccioná un contacto programado", list(opciones.keys()))
        fila_seleccionada = opciones[etiqueta]
        conversacion_seleccionada = str(fila_seleccionada["conversacion_id"]).strip()
    else:
        st.warning("No se encontró conversaciones/conversaciones.json o no contiene registros válidos.")
        fila_seleccionada = {}
        conversacion_seleccionada = st.text_input("ID de conversación", placeholder="Ej.: V09").strip()

    if conversacion_seleccionada and conversacion_seleccionada != st.session_state.conversacion_id:
        reiniciar_estado_visual(conversacion_seleccionada)

    if fila_seleccionada:
        st.write(f"**Cliente:** {fila_seleccionada.get('cliente_id', '—')}")
        st.write(f"**Fecha:** {fila_seleccionada.get('fecha', '—')}")

    iniciar = st.button(
        "▶ Iniciar contacto", use_container_width=True,
        disabled=(not conversacion_seleccionada or st.session_state.conversacion_activa),
    )
    finalizar = st.button(
        "■ Finalizar conversación", use_container_width=True,
        disabled=not st.session_state.conversacion_activa,
    )

    if finalizar:
        st.session_state.conversacion_activa = False
        st.info("Conversación finalizada. El historial queda visible en pantalla.")

    if iniciar:
        if conversacion_seleccionada in agente.SESIONES:
            st.error("Esta conversación ya fue iniciada en este proceso. Elegí otra o reiniciá Streamlit para repetirla.")
        else:
            with st.spinner("El Personal Shopper está iniciando el contacto..."):
                respuesta, salida = ejecutar_turno(None, conversacion_seleccionada)
            agregar_actividad(salida)
            st.session_state.historial.append({"role": "assistant", "content": respuesta})
            st.session_state.conversacion_activa = True
            sesion = agente.SESIONES.get(conversacion_seleccionada, {})
            contexto = sesion.get("contexto", {})
            st.session_state.contexto_contacto = contexto
            st.session_state.cliente_id = contexto.get("cliente_id")
            st.session_state.carrito_actual = carrito_verificado_en_turno(
                conversacion_seleccionada
            )

    st.divider()
    st.caption("El carrito solo se modifica mediante el flujo de propuesta y confirmación del cliente.")


col_chat, col_info = st.columns([2.05, 1], gap="large")

with col_chat:
    estado = "Activa" if st.session_state.conversacion_activa else "Finalizada" if st.session_state.historial else "Sin iniciar"
    estado_clase = "status-pill" if st.session_state.conversacion_activa else "status-pill status-off"
    cliente_header = st.session_state.cliente_id or "Cliente pendiente"
    st.markdown(
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:1rem;'>"
        f"<div><h3 style='margin:0;'>💬 Conversación con el cliente</h3>"
        f"<div class='section-note'>{html.escape(str(cliente_header))} · {html.escape(str(st.session_state.conversacion_id or 'Sin conversación'))}</div></div>"
        f"<span class='{estado_clase}'>{estado}</span></div>",
        unsafe_allow_html=True,
    )
    st.divider()

    if not st.session_state.historial:
        st.info("Seleccioná un contacto en el panel izquierdo y presioná **Iniciar contacto**. Después podrás responder como si fueras el cliente.")

    for mensaje in st.session_state.historial:
        es_cliente = mensaje["role"] == "user"
        with st.chat_message(
            mensaje["role"],
            avatar="👤" if es_cliente else "💊",
        ):
            st.markdown(mensaje["content"])

    if st.session_state.conversacion_activa:
        mensaje_cliente = st.chat_input("Escribí acá la respuesta del cliente…", key="entrada_cliente")
        if mensaje_cliente and mensaje_cliente.strip():
            mensaje_limpio = mensaje_cliente.strip()
            st.session_state.historial.append({"role": "user", "content": mensaje_limpio})
            with st.spinner("💊 El asistente está escribiendo..."):
                respuesta, salida = ejecutar_turno(mensaje_limpio, st.session_state.conversacion_id)
            agregar_actividad(salida)
            st.session_state.historial.append({"role": "assistant", "content": respuesta})
            st.session_state.carrito_actual = carrito_verificado_en_turno(
                st.session_state.conversacion_id
            )
            st.rerun()
    elif st.session_state.historial:
        st.caption("🔒 Conversación finalizada. El intercambio queda disponible para su revisión.")


with col_info:
    cliente_id = st.session_state.cliente_id
    contexto = st.session_state.contexto_contacto or {}
    conversacion_id = st.session_state.conversacion_id

    st.markdown("### 📌 Resumen del contacto")
    if cliente_id:
        m1, m2 = st.columns(2)
        m1.metric("Cliente", cliente_id)
        m2.metric("Productos", len(contexto.get("productos", []) or []))
        st.caption(f"Fecha: {contexto.get('fecha', '—')} · Motivo: {contexto.get('motivo', '—')}")
        with st.expander("Ver productos del contacto", expanded=False):
            st.json(contexto.get("productos", []) or [])
    else:
        st.caption("Los datos del cliente aparecerán al iniciar el contacto.")

    tab_actividad, tab_memoria, tab_decisiones, tab_carrito = st.tabs([
        "🧭 Actividad", "🧠 Memoria", "📋 Decisiones", "🛒 Carrito"
    ])

    with tab_actividad:
        st.markdown("**Trazabilidad de la conversación**")
        if st.session_state.actividad:
            with st.container(height=430):
                for indice, evento in enumerate(st.session_state.actividad):
                    st.code(evento, language="text")
        else:
            st.caption("Las acciones del principal, auxiliar y herramientas MCP aparecerán aquí.")

    with tab_memoria:
        st.markdown("**Información persistente del cliente**")
        if cliente_id:
            memoria = cargar_memoria_cliente(cliente_id)
            preferencias = memoria.get("preferencias", []) or []
            restricciones = memoria.get("restricciones", []) or []
            no_contactar = bool(memoria.get("no_contactar", False))
            st.metric("No contactar", "Sí" if no_contactar else "No")
            st.markdown("**Preferencias**")
            if preferencias:
                for valor in preferencias:
                    st.markdown(f"- {html.escape(str(valor))}")
            else:
                st.caption("No hay preferencias guardadas.")
            st.markdown("**Restricciones**")
            if restricciones:
                for valor in restricciones:
                    st.markdown(f"- {html.escape(str(valor))}")
            else:
                st.caption("No hay restricciones guardadas.")
            if st.button("↻ Actualizar memoria", key="actualizar_memoria", use_container_width=True):
                st.rerun()
        else:
            st.caption("La memoria se mostrará al iniciar una conversación.")

    with tab_decisiones:
        st.markdown("**Decisiones registradas por el agente**")
        if cliente_id and conversacion_id:
            decisiones = cargar_decisiones(cliente_id, conversacion_id)
            if decisiones:
                for numero, decision in enumerate(reversed(decisiones), start=1):
                    titulo = f"{decision.get('tipo_decision', 'Decisión').replace('_', ' ').title()} · {decision.get('resultado', 'Sin resultado').replace('_', ' ')}"
                    with st.expander(titulo, expanded=(numero == 1)):
                        st.caption(f"Fecha: {decision.get('fecha_hora', '—')}")
                        if decision.get("sku_original"):
                            st.write(f"**SKU original:** {decision['sku_original']}")
                        if decision.get("candidatos_evaluados"):
                            st.write("**Candidatos evaluados:** " + ", ".join(map(str, decision["candidatos_evaluados"])))
                        if decision.get("sku_elegido"):
                            st.write(f"**SKU elegido:** {decision['sku_elegido']}")
                        if decision.get("criterios"):
                            st.write("**Criterios:** " + "; ".join(map(str, decision["criterios"])))
                        if decision.get("reglas_aplicadas"):
                            st.write("**Reglas aplicadas:** " + ", ".join(map(str, decision["reglas_aplicadas"])))
                        if decision.get("explicacion_cliente"):
                            st.write("**Explicación al cliente:** " + str(decision["explicacion_cliente"]))
            else:
                st.caption("Todavía no hay decisiones registradas para esta conversación.")
        else:
            st.caption("Las decisiones aparecerán al iniciar una conversación.")
        if st.button("↻ Actualizar decisiones", key="actualizar_decisiones", use_container_width=True):
            st.rerun()

    with tab_carrito:
        st.markdown("**Carrito del cliente**")
        if cliente_id:
            if st.button("↻ Consultar / actualizar carrito", key="actualizar_carrito", use_container_width=True):
                st.session_state.carrito_actual = consultar_carrito(cliente_id)
            carrito = st.session_state.get("carrito_actual")
            if carrito is None:
                st.caption(
                    "El agente todavía no consultó el carrito en este turno. "
                    "Podés hacerlo manualmente con el botón."
                )
            elif isinstance(carrito, dict) and carrito.get("error"):
                st.error(carrito["error"])
            else:
                st.json(carrito)
        else:
            st.caption("El carrito se mostrará después de iniciar una conversación.")

