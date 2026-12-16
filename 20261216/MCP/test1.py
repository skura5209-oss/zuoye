from mcp.server.mcpserver import MCPServer
import asyncio
from mineru.parser import MinerUApiParser
from mineru.parser.writer import FileBasedDataWriter

mcp_server = MCPServer(name="test1")

@mcp_server.tool()
async def parse_pdf(pdf_path: str, page_range: str = "1-5") -> str:
    """使用 MinerU 解析 PDF 文件并返回 Markdown 文本。"""
    parser = MinerUApiParser(
        api_url="http://127.0.0.1:8000",
        tier="flash",
        include_images=True,
    )
    result = await parser.parse_async(
        pdf_path,
        page_range=page_range,
        status_callback=lambda status: print(f"status: {status}"),
        cancel_on_cancel=True,
    )
    markdown_text = result.markdown()
    result.save(FileBasedDataWriter(r"./output/test2"))
    return markdown_text


if __name__ == "__main__":
    mcp_server.run(transport="sse", host="0.0.0.0", port=8001)