import anyio
from pathlib import Path

from mcp import Client, StdioServerParameters


ROOT_DIR = Path(__file__).resolve().parent

parametros_servidor = StdioServerParameters(
    command=str(ROOT_DIR / ".venv" / "bin" / "python"),
    args=["-m", "src.mcp_server.server"],
)


async def main():
    async with Client(parametros_servidor) as cliente:
        # 1. Descubrir las herramientas disponibles.
        resultado = await cliente.list_tools()

        print("Herramientas disponibles:")
        for herramienta in resultado.tools:
            print(f"- {herramienta.name}: {herramienta.description}")

        # 2. Invocar una herramienta del servidor. Probar obtener_cliente.
        resultado_cliente = await cliente.call_tool(
            "obtener_cliente",
            {"cliente_id": "C9001"},
        )

        print("\nResultado de obtener_cliente:")
        print(resultado_cliente)

        # 3. Probar buscar_complementos.
        resultado_complementos = await cliente.call_tool(
            "buscar_complementos",
            {"cliente_id": "C9001","sku_original": "S1001"},
        )

        print("\nResultado de buscar_complementos:")
        print(resultado_complementos)

        # 4. Probar buscar_sustitutos.
        resultado_sustitutos = await cliente.call_tool(
            "buscar_sustitutos",
            {"sku_original": "S1001"},
        )

        print("\nResultado de buscar_sustitutos:")
        print(resultado_sustitutos)



if __name__ == "__main__":
    anyio.run(main)