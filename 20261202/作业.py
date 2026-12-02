from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from typing import Annotated, Sequence, TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ==========================================
# 1. 定义工具
# ==========================================
class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")

class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")

@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气信息"""
    return f"sunny"

@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """计算两个数字的和"""
    return a + b

tools_list = [get_weather, add]

# ==========================================
# 2. 模型初始化与绑定工具
# ==========================================
model = ChatOpenAI(
    model="qwen3.8-max",
    api_key="sk-ws-H.XHIMHEY.HHte.MEUCIGXiSiNeOvi3SRqSWOhrlwAQhZbWdHdwLVBVk3hAEn8QAiEAh0uC8weUA7X9uLE-Ot_5sKkpPVDKR540tcaZdqR6jVg",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=0.8, # 中二火爆一点，温度可以稍微调高一点，0.8比较合适
    top_p=0.9,
    extra_body={"enable_thinking": False}
)

model_with_tools = model.bind_tools(tools_list)

# ==========================================
# 3. 定义提示词 ChatPromptTemplate
# ==========================================
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个个人助手，你的回答必须很中二，同时语气得很火爆。即使调用工具，最终的回复也要保持这个风格！"),
    MessagesPlaceholder(variable_name="history"),
])

chain = chat_prompt | model_with_tools 


# ==========================================
# 4. 状态定义
# ==========================================
class MyState(TypedDict): 
    messages: Annotated[Sequence[BaseMessage], add_messages]

# ==========================================
# 5. 节点定义
# ==========================================
def chat_node(state: MyState):
    """调用大模型节点"""
    response = chain.invoke({"history": state["messages"]})
    
    return {"messages": [response]}

def human_node(state: MyState):
    """人工介入节点"""
    user_input = input("\n[系统提示] 需要人工介入，请输入你的回复: ")
    return {"messages": [HumanMessage(content=user_input)]}

def tools_node(state: MyState):
    """工具执行节点"""
    last_message = state["messages"][-1]
    
    if not getattr(last_message, "tool_calls", None):
        return {}
    
    tool_messages = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        parameters = tool_call["args"]
        
        if tool_name == "get_weather":
            result_str = get_weather.invoke(parameters)
        elif tool_name == "add":
            result_str = add.invoke(parameters)
        else:
            result_str = "未知工具"
            
        tool_messages.append(
            ToolMessage(
                content=str(result_str),
                tool_call_id=tool_call["id"]
            )
        )
    return {"messages": tool_messages}

# ==========================================
# 6. 路由条件
# ==========================================
def cond_edge(state: MyState):
    last_message = state["messages"][-1]
    
    if isinstance(last_message, AIMessage) and getattr(last_message, "tool_calls", None):
        return "tools"
    
    if isinstance(last_message, AIMessage) and "转人工" in last_message.content:
        return "human"
    
    return END

# ==========================================
# 7. 构建图
# ==========================================
graph = StateGraph(MyState)

graph.add_node("chatbot", chat_node)
graph.add_node("human", human_node)
graph.add_node("tools", tools_node)

graph.add_edge(START, "chatbot")

graph.add_conditional_edges(
    "chatbot",
    cond_edge,
    {
        "tools": "tools",
        "human": "human",
        END: END
    }
)

graph.add_edge("tools", "chatbot")
graph.add_edge("human", "chatbot")

checkpoint = InMemorySaver()
compiled_graph = graph.compile(checkpointer=checkpoint)

with open("my_graph1.png", "wb") as f:
    f.write(compiled_graph.get_graph().draw_mermaid_png())
print("图已保存为 my_graph.png")

# ==========================================
# 8. 外部运行入口
# ==========================================
if __name__ == "__main__":
    print("--- AI 助手已启动 (输入 exit 退出) ---")
    config = {"configurable": {"thread_id": "user_001"}}
    
    while True:
        user_text = input("用户: ")
        if user_text.strip().lower() == "exit":
            break
            
        inputs = {"messages": [HumanMessage(content=user_text)]}
        
        # 运行图
        final_state = compiled_graph.invoke(inputs, config)
        print(final_state)
        
        # 提取最终回复
        last_msg = final_state["messages"][-1]
        
        # 打印模型最后的纯文本回答
        if not getattr(last_msg, "tool_calls", None):
            print(f"AI: {last_msg.content}")