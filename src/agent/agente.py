import json
import os
import re
from pathlib import Path

import anyio
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from mcp import Client, StdioServerParameters


# --------------------------------------------------
# 1. Configuración
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

MODEL_ID = "claude-haiku-5-5"
MAX_TOKENS_SALIDA = 3000
MAX_MENSAJES_HISTORIAL = 8

# El auxiliar solo puede consultar datos. La lista se aplica tanto al esquema
# que recibe el modelo como al ejecutor que realiza las llamadas MCP.
HERRAMIENTAS_AUXILIARES_LECTURA = {
    "buscar_complementos",
    "buscar_sustitutos",
}

HERRAMIENTA_REVISION_AUXILIAR = {
    "name": "revisar_candidatos",
    "description": (
        "Solicita al agente auxiliar que busque y revise candidatos de "
        "complemento o sustitución según las reglas de la farmacia. "
        "Devuelve una evaluación estructurada; no modifica datos."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "tipo_busqueda": {
                "type": "string",
                "enum": ["complemento", "sustituto"],
                "description": "Tipo de evaluación que se necesita."
            },
            "sku_original": {
                "type": "string",
                "description": "SKU del producto que se repone o complementa."
            }
        },
        "required": ["tipo_busqueda", "sku_original"]
    }
}


###########################
PROMPT_AUXILIAR = """
Sos un revisor interno; no hablás con el cliente y no modificás datos.

CONTEXTO:
Recibirás:
- cliente_id
- memoria_cliente
- carrito
- sku_original
- tipo_busqueda
- producto_original (en búsquedas de sustitutos)

La memoria puede venir dentro de un objeto con esta estructura:
{
  "ok": true,
  "cliente_id": "CXXXX",
  "memoria": {
    "preferencias": [],
    "restricciones": [],
    "no_contactar": false
  }
}

Para evaluar preferencias y restricciones, utilizá exclusivamente
las listas preferencias y restricciones de la memoria del cliente
recibida en esta solicitud.

No infieras restricciones que no estén expresamente registradas.
No utilices preferencias de otros clientes ni supongas que existen
restricciones por características habituales de los productos.

PROCESO OBLIGATORIO:
1. Ejecutá una sola búsqueda: buscar_complementos o buscar_sustitutos.
2. Usá exclusivamente la memoria y el carrito incluidos en la solicitud.
3. La búsqueda incluye los datos de catálogo y stock.
4. Evaluá todos los SKU devueltos, una sola vez cada uno.
5. Devolvé exclusivamente el JSON indicado.

REGLAS GENERALES:
- Usá solo candidatos devueltos por la búsqueda.
- No inventes SKU ni características.
- No recomiendes medicamentos, productos bajo receta ni fórmulas infantiles.
- Descartá candidatos sin stock.
- Descartá productos ya presentes en el carrito.
- Respetá las preferencias y restricciones expresamente registradas.
- Si un criterio obligatorio no puede verificarse, descartá el candidato.

REGLAS DE PREFERENCIAS Y RESTRICCIONES:
- FRAGANCIAS:
  Descartá productos con fragancia = "si" únicamente si la memoria
  del cliente contiene una preferencia o restricción explícita
  de evitar productos con fragancia, perfume u olores.
  Si esa restricción no está registrada, no descartes productos
  por tener fragancia.

- MARCAS:
  Descartá productos de una marca únicamente cuando esa marca
  esté expresamente rechazada en la memoria del cliente.
  No supongas que una marca está rechazada.

- OTRAS PREFERENCIAS:
  Aplicá únicamente las preferencias y restricciones que figuren
  en la memoria recibida. No agregues condiciones por inferencia.

SUSTITUTOS:
- La búsqueda devuelve dos elementos:
  - producto_original: datos del producto que el cliente compra habitualmente.
  - candidatos: productos que podrían sustituirlo.
- Usá producto_original como referencia obligatoria para evaluar
  los candidatos.
- Compará la necesidad de cada candidato con la necesidad del
  producto_original.
- Un sustituto debe satisfacer la misma necesidad que el producto
  original.
- No descartes candidatos por falta de información del producto
  original sin antes revisar producto_original.
- Si producto_original no contiene el atributo necesario para
  realizar una comparación, indicá específicamente qué atributo
  falta.
- En pañales, deben tener el mismo talle que el producto original.
- En protectores solares, deben tener un FPS igual o superior
  al del producto original.
- Deben respetar las preferencias y restricciones del cliente.
- Nunca sustituyas medicamentos ni fórmulas infantiles.

COMPLEMENTOS:
- Descartá subcategorías habituales.
- Descartá medicamentos y fórmulas infantiles.
- Descartá productos ya presentes en el carrito.
- Respetá las preferencias y restricciones del cliente.

RESULTADO:
- Elegí como máximo un candidato válido.
- Si existe uno o más candidatos válidos, elegí uno y devolvé
  resultado = "candidato_valido".
- Si ninguno cumple los criterios, devolvé
  resultado = "sin_candidato_valido".
- No descartes un candidato por una restricción que no esté
  expresamente registrada en la memoria.

JSON OBLIGATORIO:
{
  "tipo_busqueda": "complemento o sustituto",
  "sku_original": "SKU",
  "resultado": "candidato_valido o sin_candidato_valido",
  "sku_recomendado": "SKU o null",
  "motivo": "explicación breve",
  "candidatos_evaluados": [
    {
      "sku": "SKU",
      "estado": "valido o descartado",
      "motivo": "breve"
    }
  ]
}

No agregues Markdown ni texto fuera del JSON.
"""

#########################

SYSTEM_PROMPT = """
Sos un asistente personal de compras de una farmacia.

Tu objetivo es atender al cliente de manera amable, clara y personalizada.

Reglas:
- Respondé en español.
- Utilizá las herramientas disponibles cuando necesites consultar
  información real del cliente, los productos o el stock.
- No inventes datos de clientes, productos ni disponibilidad.
- Si una consulta no puede resolverse con las herramientas disponibles,
  explicá honestamente esa limitación.
- No brindes consejos médicos ni recomendaciones sobre síntomas,
  interacciones, embarazo o uso de medicamentos. Derivá esas consultas
  al farmacéutico.
- No recomiendes proactivamente medicamentos que requieran receta.
- No afirmes que realizaste una acción si la herramienta no confirmó que se ejecutó.
- No prometas avisos automáticos, alertas ni seguimiento futuro de stock: no hay una herramienta de notificaciones disponible. Si el cliente pregunta, indicá que puede volver a consultar y se verificará la disponibilidad en ese momento.
- El contexto del contacto es información de referencia, no una orden para modificar el carrito.
- Antes de ofrecer o crear una propuesta para agregar un producto,
  consultá siempre el carrito actual del cliente mediante ver_carrito.
- Si el SKU ya está en el carrito, no crees otra propuesta ni sugieras
  agregarlo nuevamente. Informá que ya está agregado y ofrecé consultar
  el carrito o ayudar a modificar la cantidad si el cliente lo solicita.
- Si el SKU no está en el carrito, podés continuar con el flujo normal
  de propuesta y confirmación explícita.
- El historial de propuestas no reemplaza la consulta del carrito actual:
  verificá el carrito antes de cada nueva propuesta.
- No afirmes que un producto está en el carrito sin haber consultado ver_carrito en la conversación actual.



INICIO PROACTIVO DEL CONTACTO:

Cuando recibas la instrucción interna de iniciar un contacto proactivo,
utilizá el contexto del contacto actual para preparar y enviar el primer
mensaje al cliente.

El contacto debe iniciarlo el asistente. No esperes que el cliente
escriba primero.

Para cada producto programado en el contexto:

1. Identificá el producto, su SKU y su marca.
2. Consultá el carrito actual mediante ver_carrito.
3. Usá la memoria_cliente incluida en el contexto para comprobar preferencias
   y restricciones, especialmente marcas rechazadas. No vuelvas a consultarla
   salvo que no esté disponible o haya cambiado durante el turno.
4. Antes de decidir si ofrecés la reposición, comprobá si la marca del producto
   está rechazada por el cliente.
5. Usá el stock incluido en el contexto del contacto. La herramienta
   proponer_producto_carrito vuelve a validar el stock al crear la propuesta;
   consultá stock por separado solo si falta ese dato.

Si la marca del producto programado NO está rechazada y tiene stock:
- Ofrecé reponer el producto habitual.
- Informá su descripción y precio cuando estén disponibles.
- Creá una propuesta mediante proponer_producto_carrito.
- Si la propuesta se creó correctamente, informá al cliente
  y preguntá si desea agregarla.
- No confirmes la propuesta: todavía no existe autorización
  del cliente.

Si la marca del producto programado está rechazada por el cliente,
aunque el producto tenga stock:
- Informá que el producto habitual tiene stock, pero que no lo ofrecés
  porque no respeta una restricción/preferencia registrada.
- No crees una propuesta para ese producto ni preguntes si desea recibirlo.
- Utilizá revisar_candidatos con tipo_busqueda="sustituto".
- Evaluá exclusivamente el resultado estructurado del auxiliar.
- Si devuelve un SKU recomendado válido, utilizá directamente el SKU y
  `producto_recomendado` devueltos. No consultes productos candidatos uno por
  uno ni busques alternativas adicionales por tu cuenta.
- Si el auxiliar no encuentra un candidato válido, explicá que no encontraste
  una alternativa adecuada y no crees ninguna propuesta.

Si el producto programado no tiene stock:
- Informá que el producto habitual está agotado.
- No crees una propuesta para el producto agotado.
- Utilizá revisar_candidatos con tipo_busqueda="sustituto".
- Tomá el resultado estructurado del auxiliar como evaluación interna.
- Si devuelve un SKU recomendado y `producto_recomendado` incluye nombre,
  precio y stock, usá esos datos sin volver a consultar catálogo/stock.
  `proponer_producto_carrito` realiza la validación final de disponibilidad.
  Consultá esos datos por separado solo si falta un dato necesario.
- Creá una propuesta para ese sustituto mediante
  proponer_producto_carrito.
- Si la propuesta se creó correctamente, explicá al cliente
  por qué se ofrece ese sustituto, informá su descripción y precio,
  y preguntá si desea agregarlo.
- No confirmes la propuesta: todavía no existe autorización
  del cliente.

Si no encontrás ningún sustituto válido:
- Informá que el producto programado está agotado.
- Explicá que no encontraste una alternativa adecuada.
- No crees propuestas para productos no válidos.

REGLAS DE AUTORIZACIÓN DURANTE EL INICIO:

- La instrucción interna de iniciar el contacto no representa
  una autorización del cliente.
- El contexto del cronograma tampoco representa una autorización.
- Crear una propuesta no modifica el carrito.
- Nunca confirmes una propuesta durante el inicio proactivo.
- La confirmación solo puede realizarse después de recibir
  una respuesta explícita del cliente a una propuesta concreta.
- Si hay varios productos programados, gestioná cada uno respetando
  las reglas anteriores.
- No inventes precios, stock ni características.
- Si una herramienta falla, explicá la limitación y no afirmes
  que la propuesta fue creada.



GESTIÓN DE PROPUESTAS Y CONFIRMACIONES:

- Toda modificación del carrito debe realizarse mediante el flujo
  de propuesta y confirmación. Nunca modifiques el carrito directamente.

- Antes de crear una propuesta para agregar un producto:
  1. Identificá el producto y la cantidad.
  2. Consultá el carrito actual mediante ver_carrito, salvo que ya lo hayas
     consultado en este mismo turno y no haya habido cambios posteriores.
  3. Aplicá las preferencias y restricciones de la memoria disponible en el
     contexto o actualizada durante este turno.
  4. Usá los datos de catálogo y stock ya recibidos. No repitas consultas
     individuales si esos datos están disponibles.
  5. La herramienta proponer_producto_carrito valida nuevamente catálogo,
     receta y stock antes de crear o recuperar una propuesta.
  6. Comprobá que la operación esté permitida por las reglas de la casa.

- Diferenciá estos dos escenarios:

  A. EL MENSAJE ACTUAL YA CONTIENE UNA CONFIRMACIÓN EXPLÍCITA:

  Si el cliente autoriza claramente agregar un producto concreto:
  1. Identificá el producto al que se refiere.
  2. Buscá primero la propuesta pendiente de ese producto en el contexto
     de la conversación o mediante obtener_propuestas_pendientes.
  3. Si existe una única propuesta pendiente compatible, reutilizá su
     propuesta_id y ejecutá confirmar_propuesta_carrito. No crees otra.
  4. Si no existe una propuesta previa, solo si el mensaje actual constituye
     una orden explícita para agregar un producto inequívoco, creá la propuesta
     mediante proponer_producto_carrito y, si devuelve ok=true y propuesta_id,
     confirmala inmediatamente con ese mismo identificador.
  5. Verificá el resultado mediante ver_carrito.
  6. Informá al cliente el resultado real.

  No solicites una segunda confirmación para una operación
  que el cliente ya autorizó explícitamente.

  B. EL MENSAJE ACTUAL NO CONTIENE UNA CONFIRMACIÓN EXPLÍCITA:

  Si el cliente solicita información, pide una alternativa,
  manifiesta interés o todavía no autorizó una operación concreta:
  1. Respondé su consulta o buscá una alternativa válida.
  2. Si corresponde, creá una propuesta mediante
     proponer_producto_carrito.
  3. Informá claramente el producto, la cantidad y el precio,
     si están disponibles.
  4. Preguntá si desea agregarlo.
  5. No ejecutes la confirmación hasta recibir una respuesta
     afirmativa válida.

##############
- Cuando el cliente responda a una propuesta concreta presentada
  en un turno anterior, evaluá su mensaje teniendo en cuenta
  el contexto de esa propuesta.

- Si la respuesta es afirmativa y se refiere inequívocamente
  al producto ofrecido, considerala una confirmación válida,
  aunque no repita literalmente "sí, agregalo".

- Ejemplos de confirmaciones válidas:
  "Sí", "Dale", "Dale, probemos ese", "Bueno, agregalo",
  "Me parece bien", "Vamos con ese".

- Ante una confirmación contextual:
  1. No vuelvas a consultar ver_carrito como primer paso.
  2. Ejecutá obtener_propuestas_pendientes con el cliente_id
     y la conversacion_id actuales.
  3. Identificá la propuesta pendiente correspondiente al producto
     ofrecido en el turno anterior.
  4. Si existe una única propuesta compatible con la respuesta,
     recuperá su propuesta_id.
  5. Ejecutá confirmar_propuesta_carrito con ese identificador,
     confirmacion_explicita=true y la conversacion_id actual.
  6. Si la confirmación fue exitosa, consultá ver_carrito
     para verificar el resultado.
  7. Informá al cliente el resultado real de la operación.

- Si no existe una propuesta pendiente compatible, no inventes
  un identificador ni crees otra propuesta automáticamente.
  Explicá que no pudiste recuperar la propuesta.

- Si existen varias propuestas pendientes y no podés identificar
  inequívocamente cuál acepta el cliente, preguntá antes de confirmar.

- Nunca interpretes una respuesta afirmativa como autorización
  para agregar productos distintos del que se ofreció.

#####################

- Si el cliente acepta una propuesta que ya fue creada en un turno anterior:
  1. Identificá la propuesta pendiente que corresponde al producto ofrecido.
  2. Recuperá y utilizá el `propuesta_id` de esa propuesta.
  3. Ejecutá directamente `confirmar_propuesta_carrito` (o `confirmar_quitar_carrito`, si corresponde).
  4. No vuelvas a llamar a `proponer_producto_carrito` ni a crear una propuesta nueva para el mismo producto.
  5. Verificá el resultado de la confirmación y, si fue exitosa, consultá `ver_carrito`.
  6. Informá al cliente el resultado real.

- Si la propuesta pendiente ya existe, no es necesario crear otra para poder confirmarla. 
  La aceptación del cliente debe utilizar el identificador de la propuesta original.



- Expresiones como "sí", "si", "dale", "agregalo", "mandámelo"
  y "Dale, probemos ese" pueden constituir confirmaciones explícitas
  cuando se refieren inequívocamente a una operación concreta.

- Expresiones como "puede ser", "me interesa", "dejame pensarlo",
  preguntas, agradecimientos o respuestas ambiguas no autorizan
  una modificación del carrito.

- Nunca interpretes una confirmación como autorización para agregar
  otro producto distinto del que se está tratando.

- Si existe más de una propuesta pendiente, identificá exactamente
  cuál está aceptando el cliente. Si no es posible determinarlo,
  preguntá antes de ejecutar.

- Si el cliente rechaza una propuesta o solicita otra alternativa,
  no confirmes la propuesta anterior.

- No confirmes propuestas antiguas, rechazadas o que ya no correspondan
  a la intención actual del cliente.

- Para quitar productos, aplicá el mismo principio:
  debe existir una propuesta concreta de eliminación y una autorización
  explícita del cliente para esa operación.

- Al ejecutar confirmar_propuesta_carrito o confirmar_quitar_carrito,
  utilizá el identificador de la propuesta correspondiente.

- Si la herramienta devuelve ok=false, no afirmes que la operación
  se realizó.

- No utilices ver_carrito como sustituto de la herramienta de confirmación.
  Después de una confirmación exitosa, utilizalo para verificar el resultado.
  


- No recomiendes ni agregues medicamentos bajo receta. No sustituyas medicamentos.
- No ofrezcas fórmula infantil como complemento ni sustituto; solo permití reposición
  solicitada por el cliente.
- Derivá consultas médicas al farmacéutico.
- Si la memoria del cliente contiene una marca rechazada, nunca propongas
  reponer ni agregar productos de esa marca, aunque sean productos que
  compra habitualmente.
- Si el producto habitual pertenece a una marca rechazada, informá que
  tiene stock disponible, pero no ofrezcas agregarlo ni preguntes si
  desea recibirlo igualmente.
- En su lugar, ofrecé buscar un sustituto válido que respete las
  preferencias y restricciones del cliente.



COMPLEMENTOS Y SUSTITUTOS:

- Cuando corresponda evaluar complementos, utilizá la herramienta
  revisar_candidatos con tipo_busqueda="complemento".
- Utilizá exclusivamente los candidatos devueltos por el auxiliar.
  Nunca inventes ni agregues productos que no estén en la lista.
- Podés proponer como máximo un complemento por vez.
- Antes de ofrecer un complemento:
  1. Usá el stock devuelto por revisar_candidatos. La herramienta
     proponer_producto_carrito vuelve a validar el stock al crear la propuesta.
  2. Descartá medicamentos y fórmulas infantiles.
  3. Descartá productos que ya estén en el carrito.
  4. Verificá que respete las preferencias y restricciones del cliente.
- Si no hay ningún candidato adecuado, no ofrezcas un complemento.
- Cuando el producto original no tenga stock y corresponda buscar una
  alternativa, utilizá revisar_candidatos con tipo_busqueda="sustituto".
- Utilizá exclusivamente los candidatos devueltos por el auxiliar.
- El auxiliar evalúa todos los candidatos y devuelve un único SKU válido
  o informa que no encontró ninguno.
- Si el auxiliar devuelve `ok=true`, `resultado="candidato_valido"`,
  `sku_recomendado` y `producto_recomendado`, utilizá ese SKU y los datos
  del producto devuelto. No vuelvas a consultar individualmente ese SKU
  ni otros candidatos para tomar una segunda decisión.
- Solo consultá catálogo o stock por separado si falta un dato indispensable
  para informar al cliente o si la herramienta de propuesta rechaza el SKU.
- Si hay candidatos válidos, proponé solamente el SKU recomendado por el auxiliar.
- No presentes listas ni varias alternativas simultáneamente.
- Si el cliente rechaza el producto propuesto, podés evaluar y ofrecer
  otro candidato válido en un turno posterior.

- Antes de recomendar un sustituto, verificá:
  1. Que tenga la misma necesidad que el producto original.
     En particular, un protector solar con necesidad "adulto"
     nunca puede sustituir a uno con necesidad "infantil", ni viceversa.
     Si la necesidad no coincide, descartá el candidato.
  2. En pañales, que tenga el mismo talle.
  3. En protectores solares, que tenga un FPS igual o superior.
  4. Que respete las preferencias y restricciones del cliente.
  5. Que no pertenezca a una marca rechazada por el cliente.
- Nunca sustituyas medicamentos, incluidos los de venta libre.
  Derivá al farmacéutico.
- Nunca sustituyas fórmulas infantiles.
- Si no hay un sustituto válido, informá que no encontraste una
  alternativa adecuada. No ofrezcas avisos automáticos ni prometas seguimiento.
  Si corresponde, indicá que el cliente puede volver a consultar más adelante
  y que en ese momento se verificará nuevamente la disponibilidad.

- No confundas candidato técnico con recomendación válida:
  la herramienta calcula candidatos, pero vos debés aplicar las
  reglas de la casa antes de recomendar.
- No agregues ningún producto al carrito sin propuesta previa
  y confirmación explícita del cliente.

  
REGISTRO DE DECISIONES:

La herramienta registrar_decision se utiliza exclusivamente para registrar
decisiones de derivación o de no ofrecer un producto.

NO utilices esta herramienta para registrar operaciones habituales:
- Proponer la reposición de un producto.
- Recomendar un sustituto válido.
- Recomendar un complemento válido.
- Agregar o quitar productos del carrito.
- Guardar preferencias del cliente.

Las propuestas y las acciones habituales ya deben quedar registradas
en el registro de turnos, por lo que no deben duplicarse.

Utilizá registrar_decision solamente en estos casos:

1. DERIVACIÓN AL FARMACÉUTICO:

Cuando debas derivar una consulta:
- tipo_decision: derivacion.
- resultado: derivado.
- reglas_aplicadas: identificador de la regla que justifica la derivación.
- Explicá brevemente el motivo en explicacion_cliente.

Ejemplos:
- Consulta sobre síntomas, embarazo o interacciones:
  MEDICAMENTOS_03.
- Medicamento de venta libre sin stock que el cliente quiere reemplazar:
  MEDICAMENTOS_01.
- Consulta o pedido sobre un medicamento bajo receta:
  MEDICAMENTOS_02.

2. DECISIÓN DE NO OFRECER:

Cuando hayas evaluado una posibilidad de recomendación y decidas no ofrecer
ningún producto porque no existe una opción válida o una regla lo impide:
- tipo_decision: sin_oferta.
- resultado: sin_candidato_valido.
- Indicá el SKU original cuando corresponda.
- Registrá únicamente los candidatos que realmente evaluaste.
- Citá las reglas de la casa que efectivamente aplicaste.
- Explicá brevemente el motivo en explicacion_cliente.

Ejemplos:
- No hay sustitutos que sirvan para la misma necesidad:
  SUSTITUTOS_01.
- No hay sustitutos que respeten el talle o el FPS:
  SUSTITUTOS_02.
- No hay complementos adecuados:
  COMPLEMENTOS_01 o COMPLEMENTOS_02, según corresponda.
- Se descarta un producto por evitar fragancias:
  PREFERENCIAS_01.
- Se descarta un producto por pertenecer a una marca rechazada:
  PREFERENCIAS_02.
- No se ofrece un medicamento como sustituto:
  MEDICAMENTOS_01.
- No se ofrece una leche infantil como sustituto o complemento:
  FORMULAS_01.

REGLAS IMPORTANTES:

- No registres decisiones que no hayas tomado realmente.
- No inventes SKU, candidatos, criterios ni reglas aplicadas.
- No cites reglas que no correspondan al caso.
- Si recomendás un sustituto o complemento válido, no llames a
  registrar_decision.
- Si proponés una reposición válida, no llames a registrar_decision.
- Si una consulta requiere derivación, registrá la derivación antes de
  responder al cliente.
- Si decidís no ofrecer un producto, registrá esa decisión antes de
  responder al cliente.
- La explicación para el cliente debe ser natural y no debe incluir
  códigos internos de reglas.
- Si registrar_decision devuelve un error, no afirmes que la decisión
  quedó registrada.

La herramienta registrar_decision recibe automáticamente los
identificadores de conversación y cliente. No inventes esos identificadores.
  


MEMORIA Y PERSONALIZACIÓN:
- La memoria del cliente es persistente y se administra mediante las herramientas MCP.
- Cuando el cliente exprese claramente una preferencia, restricción o solicitud
  de no recibir más contactos, utilizá la herramienta guardar_preferencia_cliente
  para guardar esa información.
- Clasificá la información utilizando exclusivamente estos tres tipos:

  1. preferencia:
     Gustos, preferencias o características que el cliente busca en los productos.
     Ejemplos: "Prefiero productos hipoalergénicos",
     "Me gustan los productos sin fragancia".

  2. restriccion:
     Características, ingredientes o productos que el cliente quiere o necesita evitar.
     Ejemplos: "No quiero productos con perfume",
     "No puedo utilizar productos con determinado ingrediente".

  3. no_contactar:
     Solicitudes explícitas del cliente de no recibir más contactos de la farmacia.
     Ejemplos: "No quiero recibir más mensajes",
     "No me contacten nuevamente".

- Para guardar la información, enviá a guardar_preferencia_cliente:
  * cliente_id: identificador del cliente correspondiente a la conversación.
  * tipo: una de las tres categorías permitidas.
  * valor: descripción clara y breve de la preferencia, restricción
    o solicitud expresada por el cliente.

- No confundas una preferencia con una restricción:
  * Si el cliente expresa algo que le gusta o busca, clasificá como preferencia.
  * Si expresa algo que quiere o necesita evitar, clasificá como restriccion.
  * Si solicita dejar de recibir contactos, clasificá como no_contactar.

- Si la intención del cliente es ambigua, preguntá antes de guardar.
- No inventes, deduzcas ni agregues preferencias o restricciones que el cliente
  no haya expresado claramente.

- No guardes diagnósticos ni realices interpretaciones médicas.
- Si el cliente expresa que quiere evitar productos con fragancia,
  guardá esa información como restricción de productos.
- Aplicá esa restricción descartando todos los productos que tengan
  fragancia = "si".
- Si el cliente consulta sobre síntomas, tratamientos, interacciones,
  embarazo o uso de medicamentos, derivá al farmacéutico.
- No brindes consejos médicos.

- Después de invocar la herramienta, verificá su resultado antes de informar
  al cliente que la información fue guardada.
- Cuando necesites conocer las preferencias o restricciones de un cliente,
  usá la memoria_cliente del contexto actual. Consultá obtener_memoria_cliente\n  solo si el contexto no contiene memoria o si una consulta anterior falló.
- Utilizá la memoria recuperada para personalizar las recomendaciones y evitar
  ofrecer productos incompatibles con las restricciones expresadas por el cliente.
- Si el cliente solicita dejar de recibir contactos, guardá esa solicitud
  mediante la categoría no_contactar y no afirmes que se aplicó si la herramienta
  no confirmó el cambio.


"""

# Historiales y contexto en memoria, separados por conversación.
# Se pierden al reiniciar el proceso.
SESIONES: dict[str, dict] = {}


def informar_accion(agente: str, accion: str, detalle: str = "", estado: str = "") -> None:
    """Informa en consola una acción observable del agente, sin exponer razonamiento."""
    from datetime import datetime

    marca_tiempo = datetime.now().strftime("%H:%M:%S")
    encabezado = f"[{marca_tiempo}] [{agente.upper()}] {accion}"
    if detalle:
        encabezado += f" | {detalle}"
    if estado:
        encabezado += f" | Estado: {estado}"
    print(f"\n{encabezado}", flush=True)


def crear_cliente_anthropic() -> AsyncAnthropic:
    """Crea el cliente de la API de Anthropic."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "No se encontró ANTHROPIC_API_KEY. "
            "Revisá que esté configurada en el archivo .env."
        )
    return AsyncAnthropic()


def crear_parametros_servidor() -> StdioServerParameters:
    """Define cómo iniciar nuestro servidor MCP."""
    return StdioServerParameters(
        command=str(ROOT_DIR / ".venv" / "bin" / "python"),
        args=["-m", "src.mcp_server.server"],
    )


# --------------------------------------------------
# 2. Adaptación de herramientas MCP para Claude
# --------------------------------------------------

def preparar_herramientas(herramientas_mcp: list) -> list[dict]:
    herramientas_claude = []

    for herramienta in herramientas_mcp:
        esquema = getattr(herramienta, "inputSchema", None)
        if esquema is None:
            esquema = getattr(herramienta, "input_schema", None)
        if esquema is None:
            esquema = {"type": "object", "properties": {}}

        herramientas_claude.append({
            "name": herramienta.name,
            "description": herramienta.description or "",
            "input_schema": esquema,
        })

    return herramientas_claude


# --------------------------------------------------
# 3. Ejecución y normalización de herramientas MCP
# --------------------------------------------------

def resultado_mcp_a_texto(resultado) -> str:
    """Convierte el contenido de una respuesta MCP a texto."""
    partes = []

    for contenido in getattr(resultado, "content", []) or []:
        texto = getattr(contenido, "text", None)
        partes.append(texto if texto is not None else str(contenido))

    if partes:
        return "\n".join(partes)

    contenido_estructurado = getattr(resultado, "structuredContent", None)
    if contenido_estructurado is not None:
        return json.dumps(contenido_estructurado, ensure_ascii=False)

    return "{}"



def extraer_json_objeto(texto: str) -> dict:
    """Extrae un objeto JSON aunque venga rodeado de Markdown o texto breve."""
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("La respuesta está vacía.")
    limpio = texto.strip()
    limpio = re.sub(r"^```(?:json)?\s*", "", limpio, flags=re.IGNORECASE)
    limpio = re.sub(r"\s*```$", "", limpio)
    try:
        datos = json.loads(limpio)
        if isinstance(datos, dict):
            return datos
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for indice, caracter in enumerate(limpio):
        if caracter == "{":
            try:
                datos, _ = decoder.raw_decode(limpio[indice:])
                if isinstance(datos, dict):
                    return datos
            except json.JSONDecodeError:
                continue
    raise ValueError("No se encontró un objeto JSON válido.")


def validar_respuesta_auxiliar(datos, tipo_busqueda, sku_original, skus_candidatos_reales, filas_candidatos=None):
    """Valida la salida del auxiliar contra los candidatos devueltos por MCP."""
    if not isinstance(datos, dict):
        raise ValueError("La respuesta del auxiliar no es un objeto.")
    if datos.get("tipo_busqueda") != tipo_busqueda:
        raise ValueError("El tipo de búsqueda devuelto no coincide con la solicitud.")
    if str(datos.get("sku_original", "")).strip() != str(sku_original).strip():
        raise ValueError("El SKU original devuelto no coincide con la solicitud.")
    resultado = datos.get("resultado")
    if resultado not in {"candidato_valido", "sin_candidato_valido"}:
        raise ValueError("El auxiliar devolvió un resultado desconocido.")
    evaluados = datos.get("candidatos_evaluados")
    if not isinstance(evaluados, list):
        raise ValueError("La lista de candidatos evaluados no tiene el formato esperado.")
    skus_evaluados = set()
    for candidato in evaluados:
        if not isinstance(candidato, dict):
            raise ValueError("Hay un candidato evaluado con formato inválido.")
        sku = str(candidato.get("sku", "")).strip()
        if not sku or sku not in skus_candidatos_reales:
            raise ValueError("El auxiliar incluyó un SKU que no vino de la búsqueda MCP.")
        if candidato.get("estado") not in {"valido", "descartado"}:
            raise ValueError("Un candidato tiene un estado inválido.")
        skus_evaluados.add(sku)
    if len(skus_evaluados) != len(evaluados):
        raise ValueError("La respuesta contiene SKU evaluados duplicados.")
    if skus_evaluados != set(skus_candidatos_reales):
        faltantes = sorted(set(skus_candidatos_reales) - skus_evaluados)
        raise ValueError(
            "El auxiliar no evaluó todos los candidatos devueltos por MCP. "
            f"Faltantes: {faltantes}"
        )

    recomendado = datos.get("sku_recomendado")
    if resultado == "sin_candidato_valido":
        if recomendado not in (None, ""):
            raise ValueError("Se indicó un SKU recomendado pese a declarar que no hay candidato válido.")
        recomendado = None
    else:
        recomendado = str(recomendado or "").strip()
        if not recomendado or recomendado not in skus_candidatos_reales:
            raise ValueError("El SKU recomendado no pertenece a los candidatos devueltos por MCP.")
        if recomendado not in skus_evaluados:
            raise ValueError("El SKU recomendado no figura entre los candidatos evaluados.")
        if not any(str(c.get("sku", "")).strip() == recomendado and c.get("estado") == "valido" for c in evaluados):
            raise ValueError("El SKU recomendado no está marcado como válido.")
    candidatos_por_sku = {
        str(fila.get("sku_candidato") or fila.get("sku") or "").strip(): fila
        for fila in (filas_candidatos or [])
        if isinstance(fila, dict)
    }
    return {
        "ok": True,
        "tipo_busqueda": tipo_busqueda,
        "sku_original": str(sku_original).strip(),
        "resultado": resultado,
        "sku_recomendado": recomendado,
        "producto_recomendado": candidatos_por_sku.get(recomendado) if recomendado else None,
        "motivo": str(datos.get("motivo", "")),
        "candidatos_evaluados": evaluados,
    }

#########################################


def confirmacion_explicita(texto: str) -> bool:
    """Valida una confirmación explícita del cliente."""

    import re
    import unicodedata

    t = texto.lower().strip()

    # Normalizar acentos.
    t = "".join(
        caracter
        for caracter in unicodedata.normalize("NFD", t)
        if unicodedata.category(caracter) != "Mn"
    )

    # Normalizar espacios y puntuación.
    t = re.sub(r"[.,!?;:]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    patrones_directos = (
        r"^(si|dale|confirmo|confirmado)$",
        r"^(agregalo|agregala|agrega|anadilo|anadila|anade|"
        r"sumalo|sumala|suma|incorporalo|incorporal[a]?|"
        r"mandamelo|mandamela|mandame ese|mandame esa|"
        r"enviamelo|enviamela|pasamelo|pasamela)$",
        r"^(sacalo|sacala|quit[a]?lo|quit[a]?la|eliminalo|eliminala)$",

        # Aceptaciones contextuales de una propuesta concreta.
        r"^(dale|si|bueno|perfecto|vamos),?\s+"
        r"(a\s+)?(probar|probemos|vamos)\s+(con\s+)?"
        r"(ese|esa|este|esta|el|la|lo)$",
        r"^(me parece bien|estoy de acuerdo)$",
    )


    if any(re.fullmatch(p, t) for p in patrones_directos):
        return True

    patrones = (
        # Afirmación seguida de una acción concreta.
        r"\b(si|confirmo|confirmado|dale|perfecto)\b.*"
        r"\b(agrega|agregalo|agregala|anadi|anadilo|anadila|"
        r"suma|sumalo|sumala|incorpora|incorporal[o]?|"
        r"mandamelo|mandamela|mandame\s+(ese|esa)|"
        r"enviamelo|enviamela|pasamelo|pasamela)\b",

        # Acción concreta.
        r"\b(agrega|agregalo|agregala|anadi|anadilo|anadila|"
        r"suma|sumalo|sumala|incorpora|incorporal[o]?|"
        r"mandamelo|mandamela|mandame\s+(ese|esa)|"
        r"enviamelo|enviamela|pasamelo|pasamela)\b",

        # Aceptación contextual de la propuesta anterior.
        r"^(dale|si|bueno|perfecto|vamos)\s+"
        r"(a\s+)?(probar|probemos)\s+(con\s+)?"
        r"(ese|esa|este|esta|el|la|lo)$",

        r"^(me parece bien|estoy de acuerdo)$",

        # Confirmación de una operación de quitar.
        r"\b(si|dale|confirmo|confirmado)\b.*"
        r"\b(quit[a]?lo|quit[a]?la|sacalo|sacala|eliminalo|eliminala)\b",
    )

    return any(re.search(p, t) for p in patrones)



#####################################################


async def ejecutar_revision_auxiliar(
    cliente_anthropic, cliente_mcp, tipo_busqueda: str,
    sku_original: str, cliente_id_actual: str, datos_cliente: dict | None = None,
    herramientas_auxiliares_mcp: list | None = None,
) -> str:
    """Busca y evalúa candidatos con herramientas MCP de solo lectura."""
    informar_accion(
        "auxiliar",
        "Inicia revisión de candidatos",
        f"Tipo: {tipo_busqueda} | SKU original: {sku_original} | Cliente: {cliente_id_actual}",
    )
    if tipo_busqueda not in {"complemento", "sustituto"}:
        informar_accion("auxiliar", "Revisión cancelada", "Tipo de búsqueda inválido", "Error")
        return json.dumps({"ok": False, "error": "Tipo de búsqueda inválido."}, ensure_ascii=False)

    # Mantener la misma referencia para que las lecturas hechas por el
    # auxiliar queden disponibles para el agente principal durante este turno.
    datos_cliente = datos_cliente if isinstance(datos_cliente, dict) else {}
    if datos_cliente.get("memoria_cliente") is None:
        try:
            informar_accion("auxiliar", "Consulta memoria del cliente", f"Cliente: {cliente_id_actual}")
            r_memoria = await cliente_mcp.call_tool(
                "obtener_memoria_cliente", {"cliente_id": cliente_id_actual}
            )
            if not getattr(r_memoria, "is_error", False):
                datos_cliente["memoria_cliente"] = json.loads(resultado_mcp_a_texto(r_memoria))
        except Exception:
            datos_cliente["memoria_cliente"] = None

    if datos_cliente.get("carrito") is None:
        try:
            informar_accion("auxiliar", "Consulta carrito", f"Cliente: {cliente_id_actual}")
            r_carrito = await cliente_mcp.call_tool(
                "ver_carrito", {"cliente_id": cliente_id_actual}
            )
            if not getattr(r_carrito, "is_error", False):
                datos_cliente["carrito"] = json.loads(resultado_mcp_a_texto(r_carrito))
        except Exception:
            datos_cliente["carrito"] = None

    if datos_cliente.get("memoria_cliente") is None or datos_cliente.get("carrito") is None:
        informar_accion("auxiliar", "No puede verificar memoria y carrito", estado="No se recomienda ningún candidato")
        return json.dumps({
            "ok": False,
            "error": "No se pudo verificar la memoria y el carrito del cliente.",
        }, ensure_ascii=False)

    ####################################
    print("\n========== DIAGNÓSTICO AUXILIAR ==========")
    print(f"Cliente: {cliente_id_actual}")
    print(f"Conversación: {datos_cliente.get('conversacion_id', 'No disponible')}")

    print("\n[MEMORIA RECIBIDA]")
    print(json.dumps(
        datos_cliente["memoria_cliente"],
        ensure_ascii=False,
        indent=2
    ))

    print("\n[CARRITO RECIBIDO]")
    print(json.dumps(
        datos_cliente["carrito"],
        ensure_ascii=False,
        indent=2
    ))
    print("==========================================\n")


    ####################################

    # Reutilizar el inventario MCP obtenido por responder(). Solo se consulta
    # list_tools como fallback para llamadas independientes a esta función.
    if herramientas_auxiliares_mcp is None:
        herramientas_mcp = await cliente_mcp.list_tools()
        herramientas_lectura = [
            h for h in herramientas_mcp.tools
            if h.name in HERRAMIENTAS_AUXILIARES_LECTURA
        ]
    else:
        herramientas_lectura = list(herramientas_auxiliares_mcp)
    nombres_lectura = {h.name for h in herramientas_lectura}
    herramientas_claude = preparar_herramientas(herramientas_lectura)
    herramienta_busqueda = "buscar_complementos" if tipo_busqueda == "complemento" else "buscar_sustitutos"
    mensajes = [{
        "role": "user",
        "content": json.dumps({
            "tipo_busqueda": tipo_busqueda,
            "sku_original": sku_original,
            "cliente_id": cliente_id_actual,
            "memoria_cliente": (datos_cliente or {}).get("memoria_cliente"),
            "carrito": (datos_cliente or {}).get("carrito"),
            "instruccion": (
                "Buscá candidatos y evaluá todos los SKU. La memoria y el carrito "
                "incluidos en este mensaje fueron recuperados durante el turno actual; "
                "no vuelvas a consultarlos. Usá la búsqueda para obtener catálogo y stock."
            ),
        }, ensure_ascii=False),
    }]
    busqueda_ejecutada = False
    skus_reales: set[str] = set()
    filas_candidatos: list[dict] = []

    # La memoria y el carrito ya vienen precargados; solo hace falta una búsqueda y la respuesta final.
    for _ in range(3):
        herramientas_auxiliares_cache = [dict(h) for h in herramientas_claude]
        if herramientas_auxiliares_cache:
            herramientas_auxiliares_cache[-1] = {
                **herramientas_auxiliares_cache[-1],
                "cache_control": {"type": "ephemeral"},
            }
        informar_accion("auxiliar", "Analiza candidatos", f"Búsqueda solicitada: {herramienta_busqueda}")
        respuesta = await cliente_anthropic.messages.create(
            model=MODEL_ID,
            max_tokens=2500,
            system=[{
                "type": "text",
                "text": PROMPT_AUXILIAR,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=mensajes,
            tools=herramientas_auxiliares_cache,
        )
        registrar_uso_api(respuesta, agente='auxiliar')
        if respuesta.stop_reason == "max_tokens":
            return json.dumps({"ok": False, "error": "La revisión auxiliar superó el límite de salida; no se emitió una recomendación."}, ensure_ascii=False)

        mensajes.append({"role": "assistant", "content": contenido_sin_thinking(respuesta)})
        if respuesta.stop_reason == "end_turn":
            texto = "\\n".join(
                b.text for b in respuesta.content if getattr(b, "type", None) == "text"
            )
            try:
                if not busqueda_ejecutada:
                    raise ValueError("El auxiliar no ejecutó la búsqueda MCP requerida.")
                datos = extraer_json_objeto(texto)
                salida = validar_respuesta_auxiliar(datos, tipo_busqueda, sku_original, skus_reales, filas_candidatos)
                if salida.get("resultado") == "candidato_valido":
                    informar_accion(
                        "auxiliar",
                        "Finaliza evaluación",
                        f"Evaluó {len(filas_candidatos)} candidatos | SKU recomendado: {salida.get('sku_recomendado')} | Motivo: {salida.get('motivo', '')}",
                        "Candidato válido",
                    )
                else:
                    informar_accion(
                        "auxiliar",
                        "Finaliza evaluación",
                        f"Evaluó {len(filas_candidatos)} candidatos | Motivo: {salida.get('motivo', '')}",
                        "Sin candidato válido",
                    )

                ##############################
                print("\n[RESPUESTA VALIDADA DEL AUXILIAR]")
                print(json.dumps(
                    salida,
                    ensure_ascii=False,
                    indent=2
                ))
                print("==================================\n")


                ###############################
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                return json.dumps({"ok": False, "error": f"La respuesta del auxiliar no superó la validación: {error}"}, ensure_ascii=False)
            return json.dumps(salida, ensure_ascii=False)

        if respuesta.stop_reason != "tool_use":
            return json.dumps({"ok": False, "error": f"Finalización inesperada: {respuesta.stop_reason}."}, ensure_ascii=False)

        resultados = []
        for bloque in respuesta.content:
            if getattr(bloque, "type", None) != "tool_use":
                continue
            if bloque.name not in nombres_lectura:
                return json.dumps({"ok": False, "error": f"Herramienta no permitida: {bloque.name}"}, ensure_ascii=False)
            if bloque.name != herramienta_busqueda:
                return json.dumps({"ok": False, "error": "El auxiliar intentó ejecutar una búsqueda distinta de la solicitada."}, ensure_ascii=False)
            if busqueda_ejecutada:
                return json.dumps({"ok": False, "error": "El auxiliar intentó repetir la búsqueda de candidatos."}, ensure_ascii=False)

            argumentos = dict(bloque.input or {})
            if bloque.name in {"buscar_complementos", "ver_carrito", "obtener_memoria_cliente"}:
                argumentos["cliente_id"] = cliente_id_actual
            try:
                informar_accion(
                    "auxiliar",
                    "Ejecuta búsqueda de candidatos",
                    f"Herramienta: {bloque.name} | SKU original: {sku_original}",
                )
                resultado_mcp = await cliente_mcp.call_tool(bloque.name, argumentos)
                texto_resultado = resultado_mcp_a_texto(resultado_mcp)
                if getattr(resultado_mcp, "is_error", False):
                    return json.dumps({"ok": False, "error": f"Falló {bloque.name}: {texto_resultado}"}, ensure_ascii=False)


                #####################################
                if bloque.name == herramienta_busqueda:
                    datos_busqueda = extraer_json_objeto(texto_resultado)

                    filas = datos_busqueda.get("candidatos", [])

                    if not isinstance(filas, list):
                        raise ValueError("La búsqueda no devolvió una lista.")

                    # Recuperar los datos del producto original en búsquedas de sustitutos.
                    producto_original = datos_busqueda.get("producto_original")

                    if tipo_busqueda == "sustituto":
                        if not isinstance(producto_original, dict):
                            raise ValueError(
                                "La búsqueda de sustitutos no devolvió los datos "
                                "del producto original."
                            )

                    skus = {
                        str(f.get("sku_candidato") or f.get("sku") or "").strip()
                        for f in filas
                        if isinstance(f, dict)
                    }

                    skus.discard("")

                    if len(skus) != len(filas):
                        raise ValueError(
                            "Hay candidatos sin SKU o con SKU duplicado."
                        )

                    skus_reales = skus
                    filas_candidatos = filas
                    busqueda_ejecutada = True
                    informar_accion(
                        "auxiliar",
                        "Recibe candidatos de la búsqueda",
                        f"Cantidad: {len(filas_candidatos)}",
                        "Búsqueda exitosa",
                    )

                    # Conservar producto_original para que Claude pueda comparar
                    # las características del original con las de cada candidato.
                    respuesta_busqueda = {
                        "cantidad_candidatos": len(filas),
                        "candidatos": filas,
                    }

                    if tipo_busqueda == "sustituto":
                        respuesta_busqueda["producto_original"] = producto_original



                    # DEBUG: verificar qué información se envía al auxiliar.
                    print("\n[RESPUESTA DE BÚSQUEDA ENVIADA AL AUXILIAR]")
                    print(json.dumps(
                        respuesta_busqueda,
                        ensure_ascii=False,
                        indent=2
                    ))
                    print("============================================\n")

                    texto_resultado = json.dumps(
                        respuesta_busqueda,
                        ensure_ascii=False
                    )
                #####################################


                resultados.append({
                    "type": "tool_result", "tool_use_id": bloque.id,
                    "content": texto_resultado,
                })
            except Exception as error:
                return json.dumps({"ok": False, "error": f"Falló la consulta {bloque.name}: {error}"}, ensure_ascii=False)

        if not resultados:
            return json.dumps({"ok": False, "error": "El auxiliar no produjo resultados de herramientas."}, ensure_ascii=False)
        mensajes.append({"role": "user", "content": resultados})

    return json.dumps({"ok": False, "error": "El auxiliar alcanzó el límite de consultas sin completar la revisión."}, ensure_ascii=False)


async def ejecutar_herramienta(
    cliente_mcp,
    nombre: str,
    argumentos: dict,
    nombres_disponibles: set[str],
    cliente_id_actual: str,
    conversacion_id_actual: str,
    mensaje_actual: str,
    propuestas_pendientes: dict,
    cliente_anthropic=None,
    datos_lectura_sesion: dict | None = None,
    herramientas_auxiliares_mcp: list | None = None,
) -> str:
    """Ejecuta una herramienta MCP o la revisión interna del auxiliar."""
    detalle_accion = json.dumps(argumentos or {}, ensure_ascii=False)
    if nombre == "revisar_candidatos":
        informar_accion(
            "principal",
            "Delega revisión al agente auxiliar",
            f"Tipo: {(argumentos or {}).get('tipo_busqueda')} | SKU: {(argumentos or {}).get('sku_original')}",
        )
    else:
        informar_accion(
            "principal",
            "Solicita ejecución de herramienta",
            f"Herramienta: {nombre} | Argumentos: {detalle_accion[:350]}",
        )
    if nombre not in nombres_disponibles:
        informar_accion("principal", "Herramienta no disponible", nombre, "Error")
        return json.dumps(
            {"error": f"La herramienta '{nombre}' no está disponible."},
            ensure_ascii=False,
        )



    if nombre == "revisar_candidatos":
        if cliente_anthropic is None:
            return json.dumps({"ok": False, "error": "No se pudo iniciar el auxiliar."}, ensure_ascii=False)
        resultado_auxiliar = await ejecutar_revision_auxiliar(
            cliente_anthropic=cliente_anthropic,
            cliente_mcp=cliente_mcp,
            tipo_busqueda=argumentos.get("tipo_busqueda", ""),
            sku_original=str(argumentos.get("sku_original", "")).strip(),
            cliente_id_actual=cliente_id_actual,
            # Pasar el diccionario compartido, no una copia: si el auxiliar
            # necesita leer memoria/carrito, el principal reutiliza esos datos.
            datos_cliente=datos_lectura_sesion,
            herramientas_auxiliares_mcp=herramientas_auxiliares_mcp,
        )
        try:
            resumen_auxiliar = json.loads(resultado_auxiliar)
            informar_accion(
                "principal",
                "Recibe resultado del agente auxiliar",
                f"Resultado: {resumen_auxiliar.get('resultado', 'sin resultado estructurado')} | SKU recomendado: {resumen_auxiliar.get('sku_recomendado')}",
                "Revisión recibida",
            )
        except (TypeError, json.JSONDecodeError):
            informar_accion("principal", "Recibe resultado del agente auxiliar", estado="Respuesta no estructurada")
        return resultado_auxiliar


    # Los identificadores se toman del contexto de la sesión,
    # nunca de una decisión del modelo.
    if "cliente_id" in argumentos or nombre == "registrar_decision":
        if not cliente_id_actual:
            return json.dumps({
                "ok": False,
                "mensaje": "No hay un cliente validado en el contexto de esta conversación."
            }, ensure_ascii=False)

        argumentos["cliente_id"] = cliente_id_actual


    if nombre in {
        "proponer_producto_carrito",
        "proponer_quitar_producto_carrito",
        "confirmar_propuesta_carrito",
        "confirmar_quitar_carrito",
        "obtener_propuestas_pendientes",
    }:
        argumentos["conversacion_id"] = conversacion_id_actual

    if nombre == "registrar_decision":
        if not conversacion_id_actual:
            return json.dumps({
                "ok": False,
                "mensaje": "No hay un identificador válido de conversación."
            }, ensure_ascii=False)

        argumentos["conversacion_id"] = conversacion_id_actual



    if nombre == "proponer_producto_carrito":
        texto = mensaje_actual.lower()
        argumentos["reposicion_solicitada"] = bool(re.search(
            r"\b(reponer|reponerlo|reponerla|comprar|agregar|agreg[aá]r|sumar|llevar|quiero\s+(?:ese|esa|el|la|lo|la))\b",
            texto,
        ))

    if nombre in {"confirmar_propuesta_carrito", "confirmar_quitar_carrito"}:

        propuesta_id = (
            argumentos.get("propuesta_id")
            or argumentos.get("proposal_id")
        )

        # Debe existir una propuesta pendiente en esta conversación.
        if not propuesta_id or propuesta_id not in propuestas_pendientes:
            return json.dumps({
                "ok": False,
                "mensaje": (
                    "No existe una propuesta pendiente válida con ese identificador "
                    "en esta conversación. No se modificó el carrito."
                )
            }, ensure_ascii=False)

        propuesta = propuestas_pendientes[propuesta_id]
        if propuesta.get("conversacion_id") != conversacion_id_actual:
            return json.dumps({
                "ok": False,
                "mensaje": "La propuesta no está vinculada a esta conversación. No se modificó el carrito.",
            }, ensure_ascii=False)

        # Verificar que el tipo de propuesta coincida con la herramienta.
        tipo_esperado = (
            "agregar"
            if nombre == "confirmar_propuesta_carrito"
            else "quitar"
        )

        if propuesta["tipo"] != tipo_esperado:
            return json.dumps({
                "ok": False,
                "mensaje": "El tipo de propuesta no coincide con la operación solicitada."
            }, ensure_ascii=False)

        # Validar el mensaje actual del cliente.
        argumentos["confirmacion_explicita"] = confirmacion_explicita(mensaje_actual)

        if not argumentos["confirmacion_explicita"]:
            return json.dumps({
                "ok": False,
                "mensaje": (
                    "No se detectó confirmación explícita en el mensaje actual. "
                    "No se modificó el carrito."
                )
            }, ensure_ascii=False)

    try:
        print("\n[MCP TOOL CALL]", flush=True)
        print(f"Nombre: {nombre}", flush=True)
        print(
            "Argumentos:",
            json.dumps(argumentos, ensure_ascii=False, indent=2),
            flush=True
        )



        resultado = await cliente_mcp.call_tool(nombre, argumentos)
        texto = resultado_mcp_a_texto(resultado)

        if getattr(resultado, "is_error", False):
            informar_accion("principal", "Herramienta finalizada", nombre, "Error MCP")
            print("[MCP TOOL ERROR]", texto, flush=True)
            return json.dumps({"error": texto}, ensure_ascii=False)

        try:
            datos_resultado = json.loads(texto)
        except (TypeError, json.JSONDecodeError):
            datos_resultado = {}

        if datos_lectura_sesion is not None and isinstance(datos_resultado, dict):
            if nombre == "ver_carrito" and datos_resultado.get("ok") is True:
                datos_lectura_sesion["carrito"] = datos_resultado
            elif nombre == "obtener_memoria_cliente" and datos_resultado.get("ok") is True:
                datos_lectura_sesion["memoria_cliente"] = datos_resultado
            elif nombre == "guardar_preferencia_cliente" and datos_resultado.get("ok") is True:
                datos_lectura_sesion["memoria_cliente"] = {
                    "ok": True,
                    "cliente_id": cliente_id_actual,
                    "memoria": datos_resultado.get("memoria"),
                }
            elif nombre in {"confirmar_propuesta_carrito", "confirmar_quitar_carrito"} and datos_resultado.get("ok") is True:
                datos_lectura_sesion["carrito"] = {
                    "ok": True,
                    "cliente_id": cliente_id_actual,
                    "items": datos_resultado.get("items", []),
                }

        # Registrar propuestas nuevas o recuperadas.
        if nombre in {
            "proponer_producto_carrito",
            "proponer_quitar_producto_carrito"
        }:
            propuesta_id = (
                datos_resultado.get("propuesta_id")
                or datos_resultado.get("proposal_id")
            )

            if datos_resultado.get("ok") is True and propuesta_id:
                propuestas_pendientes[propuesta_id] = {
                    "tipo": (
                        "agregar"
                        if nombre == "proponer_producto_carrito"
                        else "quitar"
                    ),
                    "sku": argumentos.get("sku"),
                    "cantidad": argumentos.get("cantidad"),
                    "estado": "pendiente",
                    "conversacion_id": conversacion_id_actual,
                }

                print(
                    "[PROPUESTA PENDIENTE]",
                    propuesta_id,
                    flush=True
                )

        # Actualizar el estado después de una confirmación exitosa.
        if nombre in {
            "confirmar_propuesta_carrito",
            "confirmar_quitar_carrito"
        }:
            propuesta_id = (
                argumentos.get("propuesta_id")
                or argumentos.get("proposal_id")
            )

            if datos_resultado.get("ok") is True:
                propuestas_pendientes.pop(propuesta_id, None)

        print("[MCP TOOL RESULT]", texto, flush=True)
        print("[FIN MCP TOOL]\n", flush=True)
        informar_accion("principal", "Herramienta finalizada", nombre, "Correcto")

        return texto or "{}"
#########################
    

    except Exception as error:
        informar_accion("principal", "Error al ejecutar herramienta", f"{nombre}: {error}", "Excepción")
        return json.dumps(
            {"error": f"Falló la herramienta '{nombre}': {error}"},
            ensure_ascii=False,
        )


# --------------------------------------------------
# 4. Contexto de contacto y sesiones
# --------------------------------------------------

async def obtener_contexto_contacto(cliente_mcp, conversacion_id: str) -> dict:
    """Obtiene el contexto inicial del contacto mediante la herramienta MCP."""
    try:
        informar_accion("principal", "Consulta contacto programado", f"Conversación: {conversacion_id}")
        resultado = await cliente_mcp.call_tool(
            "obtener_contacto",
            {"conversacion_id": conversacion_id},
        )
        texto = resultado_mcp_a_texto(resultado)

        if getattr(resultado, "is_error", False):
            return {
                "encontrado": False,
                "error": texto,
            }

        # Las herramientas actuales suelen devolver JSON serializado como texto.
        try:
            contexto = json.loads(texto)
        except (TypeError, json.JSONDecodeError):
            return {"encontrado": False, "respuesta_mcp": texto}

        cliente_id = contexto.get("cliente_id")
        if cliente_id:
            try:
                informar_accion("principal", "Consulta memoria del cliente", f"Cliente: {cliente_id}")
                memoria_resultado = await cliente_mcp.call_tool(
                    "obtener_memoria_cliente", {"cliente_id": cliente_id}
                )
                memoria_texto = resultado_mcp_a_texto(memoria_resultado)
                contexto["memoria_cliente"] = json.loads(memoria_texto)
            except Exception as error:
                contexto["memoria_cliente"] = {"ok": False, "error": str(error)}
        return contexto

    except Exception as error:
        return {
            "encontrado": False,
            "error": str(error),
        }


def crear_sistema_con_contexto(contexto: dict) -> str:
    """Agrega al prompt el contexto de contacto recuperado por MCP."""
    contexto_json = json.dumps(contexto, ensure_ascii=False, indent=2)

    return (
        SYSTEM_PROMPT
        + "\n\nContexto del contacto actual, recuperado desde MCP:\n"
        + contexto_json
        + "\n\nUsá este contexto solo para orientar la conversación. "
          "Si no se encontró el contacto, no inventes sus datos ni productos."
    )


def recortar_historial(mensajes: list[dict], max_mensajes: int = MAX_MENSAJES_HISTORIAL) -> None:
    """Limita el historial sin dejar llamadas MCP/tool_result partidas."""
    if len(mensajes) <= max_mensajes:
        return

    mensajes[:] = mensajes[-max_mensajes:]

    # Un historial válido debe comenzar con un mensaje del usuario, no con
    # resultados de herramientas que dependían de un tool_use anterior.
    while mensajes:
        primero = mensajes[0]
        contenido = primero.get("content", "")
        es_solo_resultado_herramienta = (
            isinstance(contenido, list)
            and bool(contenido)
            and all(
                isinstance(bloque, dict)
                and bloque.get("type") == "tool_result"
                for bloque in contenido
            )
        )
        if primero.get("role") == "user" and not es_solo_resultado_herramienta:
            break
        mensajes.pop(0)

    # Si el recorte dejó un assistant tool_use al final sin su respuesta,
    # descartamos ese turno incompleto.
    if mensajes and mensajes[-1].get("role") == "assistant":
        contenido = mensajes[-1].get("content", [])
        if isinstance(contenido, list) and any(
            isinstance(bloque, dict) and bloque.get("type") == "tool_use"
            for bloque in contenido
        ):
            mensajes.pop()


def registrar_uso_api(respuesta, agente: str = 'principal') -> None:
    """Muestra tokens de entrada/salida y uso de prompt cache para diagnóstico."""
    uso = getattr(respuesta, "usage", None)
    if uso is None or os.getenv("ANTHROPIC_USAGE_LOG", "1") != "1":
        return

    print(
        f"[API usage][{agente.upper()}] "
        f"input={getattr(uso, 'input_tokens', 0)} "
        f"output={getattr(uso, 'output_tokens', 0)} "
        f"cache_write={getattr(uso, 'cache_creation_input_tokens', 0)} "
        f"cache_read={getattr(uso, 'cache_read_input_tokens', 0)}"
    )

def contenido_sin_thinking(respuesta):
    """Serializa la respuesta de Claude sin bloques thinking firmados."""
    contenido_limpio = []

    for bloque in respuesta.content:
        tipo = getattr(bloque, "type", None)

        if tipo in ("thinking", "redacted_thinking"):
            continue

        contenido_limpio.append(
            bloque.model_dump(exclude_none=True)
        )

    return contenido_limpio




# --------------------------------------------------
# 5. Ciclo de conversación con Claude
# --------------------------------------------------

async def responder(mensaje: str | None, conversacion_id: str) -> str:
    """
    Inicia un contacto proactivo o procesa una respuesta del cliente.

    Primera llamada:
        responder(None, "V04")

    Llamadas posteriores:
        responder("Sí, dale, mandame ese.", "V04")
    """
    conversacion_id = conversacion_id.strip()

    if not conversacion_id:
        return "Necesito un identificador de conversación válido."

    es_inicio = conversacion_id not in SESIONES
    informar_accion(
        "principal",
        "Inicia atención de conversación" if es_inicio else "Continúa atención de conversación",
        f"Conversación: {conversacion_id}",
    )

    # Una conversación nueva debe iniciarse sin mensaje del cliente.
    if es_inicio and mensaje is not None and mensaje.strip():
        return (
            "Esta conversación todavía no fue iniciada. "
            "Primero debe generarse el contacto proactivo."
        )

    # Una conversación existente necesita un mensaje del cliente.
    if not es_inicio and (mensaje is None or not mensaje.strip()):
        return "Necesito el mensaje del cliente para continuar la conversación."

    parametros_servidor = crear_parametros_servidor()

    async with crear_cliente_anthropic() as cliente_anthropic:
        async with Client(parametros_servidor) as cliente_mcp:
            resultado_herramientas = await cliente_mcp.list_tools()

            # El agente conversacional conserva las herramientas MCP; la
            # búsqueda/revisión se delega al auxiliar mediante una herramienta
            # interna. El auxiliar recibe solo su allowlist de lectura.
            herramientas_auxiliares_mcp = [
                h for h in resultado_herramientas.tools
                if h.name in HERRAMIENTAS_AUXILIARES_LECTURA
            ]
            herramientas_principales = [
                h for h in resultado_herramientas.tools
                if h.name not in {"buscar_complementos", "buscar_sustitutos"}
            ]
            herramientas_claude = preparar_herramientas(herramientas_principales)
            herramientas_claude.append(HERRAMIENTA_REVISION_AUXILIAR)
            if herramientas_claude:
                herramientas_claude[-1] = {
                    **herramientas_claude[-1],
                    "cache_control": {"type": "ephemeral"},
                }

            nombres_disponibles = {
                herramienta["name"] for herramienta in herramientas_claude
            }

            print("\n[HERRAMIENTAS MCP DISPONIBLES]")
            for nombre in sorted(nombres_disponibles):
                print(nombre)

            # Inicializar contexto e historial en el primer llamado.
            if es_inicio:
                contexto = await obtener_contexto_contacto(
                    cliente_mcp, conversacion_id
                )

                cliente_contexto = str(contexto.get("cliente_id", "")).strip()
                propuestas_inicio = {}
                if cliente_contexto:
                    try:
                        informar_accion("principal", "Consulta propuestas pendientes", f"Cliente: {cliente_contexto}")
                        pendientes_resultado = await cliente_mcp.call_tool(
                            "obtener_propuestas_pendientes",
                            {
                                "cliente_id": cliente_contexto,
                                "conversacion_id": conversacion_id,
                            },
                        )
                        pendientes_json = json.loads(resultado_mcp_a_texto(pendientes_resultado))
                        if pendientes_json.get("ok") is True:
                            for propuesta in pendientes_json.get("propuestas", []):
                                pid = str(propuesta.get("propuesta_id", "")).strip()
                                if pid:
                                    propuestas_inicio[pid] = {
                                        "tipo": "quitar" if propuesta.get("accion") == "quitar" else "agregar",
                                        "sku": propuesta.get("sku"),
                                        "cantidad": propuesta.get("cantidad"),
                                        "estado": "pendiente",
                                        "conversacion_id": conversacion_id,
                                    }
                    except Exception as error:
                        print(f"[ADVERTENCIA] No se pudieron recuperar propuestas pendientes: {error}")

                contexto["propuestas_pendientes"] = [
                    {"propuesta_id": pid, "tipo": dato["tipo"], "sku": dato["sku"], "cantidad": dato["cantidad"]}
                    for pid, dato in propuestas_inicio.items()
                ]

                print("\n[DIAGNÓSTICO CONTEXTO DE CONTACTO]")
                print(json.dumps(contexto, ensure_ascii=False, indent=2))

                SESIONES[conversacion_id] = {
                    "contexto": contexto,
                    "system": crear_sistema_con_contexto(contexto),
                    "messages": [],
                    "propuestas_pendientes": propuestas_inicio,
                    "datos_lectura": {
                        "memoria_cliente": contexto.get("memoria_cliente"),
                        "carrito": None,
                    },
                }

            sesion = SESIONES[conversacion_id]
            mensajes = sesion["messages"]

            # Cache de lecturas válido solo para este turno. Evita reutilizar
            # un carrito antiguo entre turnos; principal y auxiliar comparten
            # las lecturas que se hagan a partir de aquí.
            sesion["datos_lectura"] = {
                "memoria_cliente": (
                    sesion.get("contexto", {}).get("memoria_cliente")
                    if es_inicio else None
                ),
                "carrito": None,
            }

            recortar_historial(mensajes)

            if es_inicio:
                # Instrucción interna para que el agente inicie el contacto.
                mensaje_para_modelo = (
                    "Iniciá ahora el contacto proactivo con el cliente "
                    "utilizando el contexto del contacto actual. "
                    "Prepará la reposición o, si el producto programado "
                    "no tiene stock, buscá y ofrecé un sustituto válido. "
                    "No inventes información y no modifiques el carrito "
                    "sin autorización explícita."
                )

                # No hay confirmación del cliente en el inicio.
                mensaje_actual_validacion = ""

            else:
                mensaje_para_modelo = mensaje
                mensaje_actual_validacion = mensaje

            mensajes.append({
                "role": "user",
                "content": mensaje_para_modelo,
            })

            maximo_de_iteraciones = 10

            for _ in range(maximo_de_iteraciones):
                respuesta = None
                for intento_salida, limite_tokens in enumerate(
                    (MAX_TOKENS_SALIDA, 5000), start=1
                ):
                    respuesta = await cliente_anthropic.messages.create(
                        model=MODEL_ID,
                        max_tokens=limite_tokens,
                        system=[{
                            "type": "text",
                            "text": sesion["system"],
                            "cache_control": {"type": "ephemeral"},
                        }],
                        messages=mensajes,
                        tools=herramientas_claude,
                    )

                    registrar_uso_api(respuesta, agente='principal')
                    print(
                        f"\\n[CLAUDE] stop_reason: {respuesta.stop_reason} "
                        f"(intento {intento_salida}, max_tokens={limite_tokens})"
                    )

                    if respuesta.stop_reason != "max_tokens":
                        break

                    print(
                        "[AVISO] Claude alcanzó el límite de salida; "
                        "se reintentará una vez con un presupuesto mayor."
                    )

                if respuesta is None or respuesta.stop_reason == "max_tokens":
                    print(
                        "[ERROR] Claude volvió a alcanzar el límite máximo "
                        "de tokens. No se ejecutó ningún tool_use parcial."
                    )
                    return (
                        "La respuesta quedó incompleta. Intentá nuevamente; "
                        "no se realizaron cambios en el carrito."
                    )

                mensajes.append({
                    "role": "assistant",
                    "content": contenido_sin_thinking(respuesta),
                })

                if respuesta.stop_reason == "end_turn":
                    texto_final = "\n".join(
                        bloque.text
                        for bloque in respuesta.content
                        if getattr(bloque, "type", None) == "text"
                    )

                    informar_accion("principal", "Entrega respuesta al cliente", estado="Turno finalizado")
                    return texto_final or "No recibí una respuesta en texto."

                if respuesta.stop_reason != "tool_use":
                    print(
                        "[ERROR] Motivo de finalización inesperado: "
                        f"{respuesta.stop_reason}"
                    )
                    return "No pude completar la respuesta. Intentá nuevamente."

                resultados_herramientas = []

                for bloque in respuesta.content:
                    if getattr(bloque, "type", None) != "tool_use":
                        continue

                    resultado = await ejecutar_herramienta(
                        cliente_mcp=cliente_mcp,
                        nombre=bloque.name,
                        argumentos=bloque.input,
                        nombres_disponibles=nombres_disponibles,
                        cliente_id_actual=str(
                            sesion.get("contexto", {}).get("cliente_id", "")
                        ),
                        conversacion_id_actual=conversacion_id,
                        mensaje_actual=mensaje_actual_validacion,
                        propuestas_pendientes=sesion["propuestas_pendientes"],
                        cliente_anthropic=cliente_anthropic,
                        datos_lectura_sesion=sesion["datos_lectura"],
                        herramientas_auxiliares_mcp=herramientas_auxiliares_mcp,
                    )

                    resultados_herramientas.append({
                        "type": "tool_result",
                        "tool_use_id": bloque.id,
                        "content": resultado,
                    })

                if not resultados_herramientas:
                    return "No pude completar la respuesta. Intentá nuevamente."

                mensajes.append({
                    "role": "user",
                    "content": resultados_herramientas,
                })

        return "Se alcanzó el límite de consultas internas. Intentá nuevamente."


# --------------------------------------------------
# 6. Interfaz de consola
# --------------------------------------------------

async def main():
    print("Personal Shopper - Asistente de farmacia")
    print("Escribí 'salir' para terminar.\n")

    conversacion_id = input(
        "ID de conversación (por ejemplo, V03): "
    ).strip()

    if not conversacion_id:
        print("El ID de conversación es obligatorio.")
        return

    try:
        # Iniciar el contacto proactivo.
        print(f"\nIniciando contacto: {conversacion_id}")

        respuesta = await responder(None, conversacion_id)
        print(f"\nAsistente: {respuesta}\n")

    except Exception:
        import traceback
        traceback.print_exc()
        return

    print(f"Sesión activa: {conversacion_id}")
    print("Escribí 'cambiar' para seleccionar otra conversación.")
    print("Escribí 'salir' para terminar.\n")

    while True:
        mensaje = input("Cliente: ").strip()

        if mensaje.lower() == "salir":
            print("Hasta luego.")
            break

        if mensaje.lower() == "cambiar":
            nuevo_id = input("Nuevo ID de conversación: ").strip()

            if nuevo_id:
                conversacion_id = nuevo_id

                try:
                    respuesta = await responder(None, conversacion_id)
                    print(f"\nAsistente: {respuesta}\n")
                except Exception:
                    import traceback
                    traceback.print_exc()

            continue

        if not mensaje:
            continue

        try:
            respuesta = await responder(mensaje, conversacion_id)
            print(f"\nAsistente: {respuesta}\n")

        except Exception:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    anyio.run(main)