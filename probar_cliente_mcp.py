import anyio
from pathlib import Path

from mcp import Client, StdioServerParameters


ROOT_DIR = Path(__file__).resolve().parent

server_parameters = StdioServerParameters(
    command=str(ROOT_DIR / ".venv" / "bin" / "python"),
    args=["-m", "src.mcp_server.server"],
)


async def main():
    async with Client(server_parameters) as client:
        # 1. Discover the available tools.
        result = await client.list_tools()

        print("Herramientas disponibles:")
        for tool in result.tools:
            print(f"- {tool.name}: {tool.description}")

        # 2. Call a server tool. Testing obtener_cliente.
        customer_result = await client.call_tool(
            "obtener_cliente",
            {"cliente_id": "C9001"},
        )

        print("\nResultado de obtener_cliente:")
        print(customer_result)

        # 3. Testing buscar_complementos.
        complements_result = await client.call_tool(
            "buscar_complementos",
            {"cliente_id": "C9001","sku_original": "S1001"},
        )

        print("\nResultado de buscar_complementos:")
        print(complements_result)

        # 4. Testing buscar_sustitutos.
        substitutes_result = await client.call_tool(
            "buscar_sustitutos",
            {"sku_original": "S1001"},
        )

        print("\nResultado de buscar_sustitutos:")
        print(substitutes_result)



if __name__ == "__main__":
    anyio.run(main)
