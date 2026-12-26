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

        # 2. Call a server tool. Testing get_customer.
        customer_result = await client.call_tool(
            "get_customer",
            {"customer_id": "C9001"},
        )

        print("\nResultado de get_customer:")
        print(customer_result)

        # 3. Testing find_complement_candidates.
        complements_result = await client.call_tool(
            "find_complement_candidates",
            {"customer_id": "C9001","original_sku": "S1001"},
        )

        print("\nResultado de find_complement_candidates:")
        print(complements_result)

        # 4. Testing find_substitute_candidates.
        substitutes_result = await client.call_tool(
            "find_substitute_candidates",
            {"original_sku": "S1001"},
        )

        print("\nResultado de find_substitute_candidates:")
        print(substitutes_result)



if __name__ == "__main__":
    anyio.run(main)
