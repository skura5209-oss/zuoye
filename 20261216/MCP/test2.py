from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

path = r"C:\Users\Student\Desktop\MCP_1\18-Docker.pdf"
llm = ChatOpenAI(model="qwen3.8-max",
                 base_url="https://ws-l1una3qgrxi4dqsc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                 api_key="sk-ws-H.XHIMHEY.QWW3.MEYCIQC8QeAPqipSzJY9alDCyntH1c8GhoB80xjCRVwq3ic8QwIhALKWC8aG25N2W45_xYtQdBRXOSV76P-6xVwhOAluwzOH")

mcp_server_config = {
    "pdf-mcp": {
     "transport": "sse",
      "url": "http://localhost:8001/sse"
    }
  }  

client = MultiServerMCPClient(mcp_server_config)

async def create_agent_test():
        # 获取MCP工具
        tools = await client.get_tools()
        print(tools)

        agent = create_agent(llm, tools)
        result = await agent.ainvoke({"messages":[("human","帮我解析'C:\\Users\\Student\\Desktop\\MCP_1\\18-Docker.pdf'的pdf文件")]})
        print(result)


if __name__ == "__main__":
    asyncio.run(create_agent_test())