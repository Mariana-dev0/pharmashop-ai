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


def load_conversations() -> list[dict]:
    path = ROOT_DIR / "conversaciones" / "conversaciones.json"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file_handle:
        data = json.load(file_handle)
    if isinstance(data, dict):
        data = data.get("conversaciones", [])
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict) and row.get("conversacion_id")]


def read_json_safe(path: Path, default_value):
    try:
        if not path.exists():
            return default_value
        with path.open(encoding="utf-8") as file_handle:
            return json.load(file_handle)
    except (OSError, json.JSONDecodeError):
        return default_value


def load_customer_memory(customer_id: str) -> dict:
    memories = read_json_safe(ROOT_DIR / "conversaciones" / "memoria_clientes.json", {})
    if not isinstance(memories, dict):
        return {}
    memory = memories.get(str(customer_id), {})
    return memory if isinstance(memory, dict) else {}


def load_decisions(customer_id: str, conversation_id: str) -> list[dict]:
    decisions = read_json_safe(ROOT_DIR / "conversaciones" / "decisiones.json", [])
    if not isinstance(decisions, list):
        return []
    return [
        decision for decision in decisions
        if isinstance(decision, dict)
        and str(decision.get("cliente_id", "")) == str(customer_id)
        and str(decision.get("conversacion_id", "")) == str(conversation_id)
    ]


def run_turn(message: str | None, conversation_id: str) -> tuple[str, str]:
    output = io.StringIO()
    try:
        with redirect_stdout(output):
            response = anyio.run(agente.responder, message, conversation_id)
        error = ""
    except Exception as exc:
        response = "No se pudo procesar el turno. Revisá el detalle de actividad."
        error = f"{type(exc).__name__}: {exc}"
    return str(response), output.getvalue() + (f"\\n[ERROR FRONTEND] {error}" if error else "")


async def look_up_cart_async(customer_id: str) -> str:
    params = agente.crear_parametros_servidor()
    async with Client(params) as mcp_client:
        result = await mcp_client.call_tool("ver_carrito", {"cliente_id": customer_id})
        return agente.resultado_mcp_a_texto(result)


def look_up_cart(customer_id: str) -> dict | str:
    try:
        text = anyio.run(look_up_cart_async, customer_id)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    except Exception as exc:
        return {"error": f"No se pudo consultar el carrito: {exc}"}


def verified_cart_in_turn(conversation_id: str):
    """Return the cart the agent already looked up in the current turn."""
    session = agente.SESIONES.get(conversation_id, {})
    read_data = session.get("datos_lectura", {})
    return read_data.get("carrito") if isinstance(read_data, dict) else None


def add_activity(text: str) -> None:
    patterns = (
        "[PRINCIPAL]", "[AUXILIAR]", "[MCP TOOL CALL]", "[MCP TOOL RESULT]",
        "[API usage]", "[PROPUESTA PENDIENTE]", "[ERROR", "[ADVERTENCIA]",
    )
    events = [
        line.strip() for line in text.splitlines()
        if any(pattern in line for pattern in patterns)
    ]
    st.session_state.actividad.extend(events)
    st.session_state.actividad = st.session_state.actividad[-100:]


def reset_visual_state(conversation_id: str) -> None:
    st.session_state.conversacion_id = conversation_id
    st.session_state.conversacion_activa = False
    st.session_state.historial = []
    st.session_state.actividad = []
    st.session_state.cliente_id = None
    st.session_state.contexto_contacto = {}
    st.session_state.pop("carrito_actual", None)


for key, value in {
    "conversacion_id": None, "conversacion_activa": False,
    "historial": [], "actividad": [], "cliente_id": None,
    "contexto_contacto": {}, "carrito_actual": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = value


with st.sidebar:
    st.header("Conversación")
    conversations = load_conversations()

    if conversations:
        options = {}
        for row in conversations:
            conv_id = str(row.get("conversacion_id", "")).strip()
            customer = str(row.get("cliente_id", "Cliente sin identificar"))
            date = str(row.get("fecha", ""))
            options[f"{conv_id} · {customer} · {date}"] = row
        label = st.selectbox("Seleccioná un contacto programado", list(options.keys()))
        selected_row = options[label]
        selected_conversation = str(selected_row["conversacion_id"]).strip()
    else:
        st.warning("No se encontró conversaciones/conversaciones.json o no contiene registros válidos.")
        selected_row = {}
        selected_conversation = st.text_input("ID de conversación", placeholder="Ej.: V09").strip()

    if selected_conversation and selected_conversation != st.session_state.conversacion_id:
        reset_visual_state(selected_conversation)

    if selected_row:
        st.write(f"**Cliente:** {selected_row.get('cliente_id', '—')}")
        st.write(f"**Fecha:** {selected_row.get('fecha', '—')}")

    start_pressed = st.button(
        "▶ Iniciar contacto", use_container_width=True,
        disabled=(not selected_conversation or st.session_state.conversacion_activa),
    )
    finish_pressed = st.button(
        "■ Finalizar conversación", use_container_width=True,
        disabled=not st.session_state.conversacion_activa,
    )

    if finish_pressed:
        st.session_state.conversacion_activa = False
        st.info("Conversación finalizada. El historial queda visible en pantalla.")

    if start_pressed:
        if selected_conversation in agente.SESIONES:
            st.error("Esta conversación ya fue iniciada en este proceso. Elegí otra o reiniciá Streamlit para repetirla.")
        else:
            with st.spinner("El Personal Shopper está iniciando el contacto..."):
                response, output = run_turn(None, selected_conversation)
            add_activity(output)
            st.session_state.historial.append({"role": "assistant", "content": response})
            st.session_state.conversacion_activa = True
            session = agente.SESIONES.get(selected_conversation, {})
            context = session.get("contexto", {})
            st.session_state.contexto_contacto = context
            st.session_state.cliente_id = context.get("cliente_id")
            st.session_state.carrito_actual = verified_cart_in_turn(
                selected_conversation
            )

    st.divider()
    st.caption("El carrito solo se modifica mediante el flujo de propuesta y confirmación del cliente.")


col_chat, col_info = st.columns([2.05, 1], gap="large")

with col_chat:
    status = "Activa" if st.session_state.conversacion_activa else "Finalizada" if st.session_state.historial else "Sin iniciar"
    status_class = "status-pill" if st.session_state.conversacion_activa else "status-pill status-off"
    customer_header = st.session_state.cliente_id or "Cliente pendiente"
    st.markdown(
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:1rem;'>"
        f"<div><h3 style='margin:0;'>💬 Conversación con el cliente</h3>"
        f"<div class='section-note'>{html.escape(str(customer_header))} · {html.escape(str(st.session_state.conversacion_id or 'Sin conversación'))}</div></div>"
        f"<span class='{status_class}'>{status}</span></div>",
        unsafe_allow_html=True,
    )
    st.divider()

    if not st.session_state.historial:
        st.info("Seleccioná un contacto en el panel izquierdo y presioná **Iniciar contacto**. Después podrás responder como si fueras el cliente.")

    for message in st.session_state.historial:
        is_customer = message["role"] == "user"
        with st.chat_message(
            message["role"],
            avatar="👤" if is_customer else "💊",
        ):
            st.markdown(message["content"])

    if st.session_state.conversacion_activa:
        customer_message = st.chat_input("Escribí acá la respuesta del cliente…", key="entrada_cliente")
        if customer_message and customer_message.strip():
            clean_message = customer_message.strip()
            st.session_state.historial.append({"role": "user", "content": clean_message})
            with st.spinner("💊 El asistente está escribiendo..."):
                response, output = run_turn(clean_message, st.session_state.conversacion_id)
            add_activity(output)
            st.session_state.historial.append({"role": "assistant", "content": response})
            st.session_state.carrito_actual = verified_cart_in_turn(
                st.session_state.conversacion_id
            )
            st.rerun()
    elif st.session_state.historial:
        st.caption("🔒 Conversación finalizada. El intercambio queda disponible para su revisión.")


with col_info:
    customer_id = st.session_state.cliente_id
    context = st.session_state.contexto_contacto or {}
    conversation_id = st.session_state.conversacion_id

    st.markdown("### 📌 Resumen del contacto")
    if customer_id:
        m1, m2 = st.columns(2)
        m1.metric("Cliente", customer_id)
        m2.metric("Productos", len(context.get("productos", []) or []))
        st.caption(f"Fecha: {context.get('fecha', '—')} · Motivo: {context.get('motivo', '—')}")
        with st.expander("Ver productos del contacto", expanded=False):
            st.json(context.get("productos", []) or [])
    else:
        st.caption("Los datos del cliente aparecerán al iniciar el contacto.")

    tab_activity, tab_memory, tab_decisions, tab_cart = st.tabs([
        "🧭 Actividad", "🧠 Memoria", "📋 Decisiones", "🛒 Carrito"
    ])

    with tab_activity:
        st.markdown("**Trazabilidad de la conversación**")
        if st.session_state.actividad:
            with st.container(height=430):
                for index, event in enumerate(st.session_state.actividad):
                    st.code(event, language="text")
        else:
            st.caption("Las acciones del principal, auxiliar y herramientas MCP aparecerán aquí.")

    with tab_memory:
        st.markdown("**Información persistente del cliente**")
        if customer_id:
            memory = load_customer_memory(customer_id)
            preferences = memory.get("preferencias", []) or []
            restrictions = memory.get("restricciones", []) or []
            do_not_contact = bool(memory.get("no_contactar", False))
            st.metric("No contactar", "Sí" if do_not_contact else "No")
            st.markdown("**Preferencias**")
            if preferences:
                for value in preferences:
                    st.markdown(f"- {html.escape(str(value))}")
            else:
                st.caption("No hay preferencias guardadas.")
            st.markdown("**Restricciones**")
            if restrictions:
                for value in restrictions:
                    st.markdown(f"- {html.escape(str(value))}")
            else:
                st.caption("No hay restricciones guardadas.")
            if st.button("↻ Actualizar memoria", key="actualizar_memoria", use_container_width=True):
                st.rerun()
        else:
            st.caption("La memoria se mostrará al iniciar una conversación.")

    with tab_decisions:
        st.markdown("**Decisiones registradas por el agente**")
        if customer_id and conversation_id:
            decisions = load_decisions(customer_id, conversation_id)
            if decisions:
                for number, decision in enumerate(reversed(decisions), start=1):
                    title = f"{decision.get('tipo_decision', 'Decisión').replace('_', ' ').title()} · {decision.get('resultado', 'Sin resultado').replace('_', ' ')}"
                    with st.expander(title, expanded=(number == 1)):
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

    with tab_cart:
        st.markdown("**Carrito del cliente**")
        if customer_id:
            if st.button("↻ Consultar / actualizar carrito", key="actualizar_carrito", use_container_width=True):
                st.session_state.carrito_actual = look_up_cart(customer_id)
            cart = st.session_state.get("carrito_actual")
            if cart is None:
                st.caption(
                    "El agente todavía no consultó el carrito en este turno. "
                    "Podés hacerlo manualmente con el botón."
                )
            elif isinstance(cart, dict) and cart.get("error"):
                st.error(cart["error"])
            else:
                st.json(cart)
        else:
            st.caption("El carrito se mostrará después de iniciar una conversación.")

