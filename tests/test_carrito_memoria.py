"""Pruebas offline para herramientas de carrito y memoria.
Ejecutar desde la raíz: python -m pytest -v tests/test_m2_carrito_memoria.py
"""
import json
import pandas as pd
import pytest
from src.mcp_server import server

@pytest.fixture
def entorno_m2(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "clientes", pd.DataFrame([{"cliente_id": "C_TEST"}]))
    monkeypatch.setattr(server, "catalogo", pd.DataFrame([
        {"sku":"S_OK","nombre":"Crema sin perfume","precio":100.0,"bajo_receta":"no"},
        {"sku":"S_RX","nombre":"Producto con receta","precio":200.0,"bajo_receta":"si"},
        {"sku":"S_FORMULA","nombre":"Fórmula infantil etapa 1","precio":300.0,"bajo_receta":"no"},
    ]))
    monkeypatch.setattr(server, "stock", pd.DataFrame([
        {"sku":"S_OK","unidades":10},{"sku":"S_RX","unidades":10},{"sku":"S_FORMULA","unidades":10},
    ]))
    monkeypatch.setattr(server, "CART_FILE", tmp_path / "carritos.json")
    monkeypatch.setattr(server, "MEMORY_FILE", tmp_path / "memoria_clientes.json")
    monkeypatch.setattr(server, "PENDING_FILE", tmp_path / "propuestas_carrito.json")
    return tmp_path

def test_propuesta_no_modifica_carrito(entorno_m2):
    p = server.proponer_producto_carrito("C_TEST", "S_OK", 1)
    assert p["ok"] and p["estado"] == "pendiente_confirmacion"
    assert server.ver_carrito("C_TEST")["items"] == []

def test_no_confirma_sin_confirmacion_explicita(entorno_m2):
    p = server.proponer_producto_carrito("C_TEST", "S_OK", 1)
    r = server.confirmar_propuesta_carrito(p["propuesta_id"], confirmacion_explicita=False)
    assert not r["ok"]
    assert server.ver_carrito("C_TEST")["items"] == []

def test_confirmacion_agrega_y_persiste_carrito(entorno_m2):
    p = server.proponer_producto_carrito("C_TEST", "S_OK", 2)
    r = server.confirmar_propuesta_carrito(p["propuesta_id"], confirmacion_explicita=True)
    assert r["ok"]
    assert server.ver_carrito("C_TEST")["items"] == [{"sku":"S_OK","cantidad":2}]

def test_confirmar_propuesta_solo_una_vez(entorno_m2):
    p = server.proponer_producto_carrito("C_TEST", "S_OK", 1)
    server.confirmar_propuesta_carrito(p["propuesta_id"], confirmacion_explicita=True)
    r = server.confirmar_propuesta_carrito(p["propuesta_id"], confirmacion_explicita=True)
    assert not r["ok"]
    assert server.ver_carrito("C_TEST")["items"] == [{"sku":"S_OK","cantidad":1}]

def test_producto_con_receta_bloqueado(entorno_m2):
    r = server.proponer_producto_carrito("C_TEST", "S_RX", 1)
    assert not r["ok"] and "receta" in r["mensaje"].lower()

def test_formula_infantil_solo_si_reposicion_solicitada(entorno_m2):
    no = server.proponer_producto_carrito("C_TEST", "S_FORMULA", 1, reposicion_solicitada=False)
    si = server.proponer_producto_carrito("C_TEST", "S_FORMULA", 1, reposicion_solicitada=True)
    assert not no["ok"] and si["ok"]

def test_stock_insuficiente_bloquea_propuesta(entorno_m2):
    r = server.proponer_producto_carrito("C_TEST", "S_OK", 11)
    assert not r["ok"] and "stock insuficiente" in r["mensaje"].lower()

def test_cantidad_invalida_bloqueada(entorno_m2):
    r = server.proponer_producto_carrito("C_TEST", "S_OK", 0)
    assert not r["ok"] and "cantidad" in r["mensaje"].lower()

def test_memoria_guarda_y_recupera_preferencia(entorno_m2):
    r = server.guardar_preferencia_cliente("C_TEST", "preferencia", "productos sin perfume")
    m = server.obtener_memoria_cliente("C_TEST")["memoria"]
    assert r["ok"] and m["preferencias"] == ["productos sin perfume"]

def test_memoria_no_duplica_preferencia(entorno_m2):
    server.guardar_preferencia_cliente("C_TEST", "preferencia", "productos sin perfume")
    server.guardar_preferencia_cliente("C_TEST", "preferencia", "productos sin perfume")
    m = server.obtener_memoria_cliente("C_TEST")["memoria"]
    assert m["preferencias"] == ["productos sin perfume"]

def test_restriccion_y_no_contactar_persisten(entorno_m2):
    server.guardar_preferencia_cliente("C_TEST", "restriccion", "no recomendar fragancias")
    server.guardar_preferencia_cliente("C_TEST", "no_contactar", "true")
    m = server.obtener_memoria_cliente("C_TEST")["memoria"]
    assert m["restricciones"] == ["no recomendar fragancias"]
    assert m["no_contactar"] is True

def test_quitar_producto_requiere_confirmacion(entorno_m2):
    p = server.proponer_producto_carrito("C_TEST", "S_OK", 1)
    server.confirmar_propuesta_carrito(p["propuesta_id"], confirmacion_explicita=True)
    q = server.proponer_quitar_producto_carrito("C_TEST", "S_OK")
    assert q["ok"] and len(server.ver_carrito("C_TEST")["items"]) == 1
    r = server.confirmar_quitar_carrito(q["propuesta_id"], confirmacion_explicita=False)
    assert not r["ok"] and len(server.ver_carrito("C_TEST")["items"]) == 1
    r = server.confirmar_quitar_carrito(q["propuesta_id"], confirmacion_explicita=True)
    assert r["ok"] and server.ver_carrito("C_TEST")["items"] == []

def test_no_proponer_sku_que_ya_esta_en_carrito(entorno_m2):
    # Simula un carrito que ya contiene el SKU.
    (entorno_m2 / "carritos.json").write_text(
        json.dumps(
            {"C_TEST": [{"sku": "S_OK", "cantidad": 1}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    resultado = server.proponer_producto_carrito("C_TEST", "S_OK", 1)

    assert not resultado["ok"]
    assert "carrito" in resultado["mensaje"].lower()

    # No debe modificar el carrito existente.
    assert server.ver_carrito("C_TEST")["items"] == [
        {"sku": "S_OK", "cantidad": 1}
    ]

    # No debe registrar una propuesta nueva.

    archivo_propuestas = entorno_m2 / "propuestas_carrito.json"

    if archivo_propuestas.exists():
        propuestas = json.loads(
            archivo_propuestas.read_text(encoding="utf-8")
        )
    else:
        propuestas = {}

    assert propuestas == {}



def test_no_crear_propuestas_pendientes_duplicadas(entorno_m2):
    primera = server.proponer_producto_carrito("C_TEST", "S_OK", 1)

    assert primera["ok"]

    segunda = server.proponer_producto_carrito("C_TEST", "S_OK", 1)

    assert not segunda["ok"]

    propuestas = json.loads(
        (entorno_m2 / "propuestas_carrito.json").read_text(encoding="utf-8")
    )

    pendientes_sku = [
        propuesta
        for propuesta in propuestas.values()
        if propuesta.get("cliente_id") == "C_TEST"
        and propuesta.get("sku") == "S_OK"
        and propuesta.get("estado") == "pendiente"
    ]

    assert len(pendientes_sku) == 1

    # Ninguna propuesta pendiente debe modificar el carrito.
    assert server.ver_carrito("C_TEST")["items"] == []
