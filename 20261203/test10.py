from typing import Annotated, TypedDict, Literal

# 核心组件引入
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import AnyMessage, MessagesState, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, SystemMessage

# ==========================================
# 1. 定义底层工具
# ==========================================
class Weather(BaseModel):
    city: str = Field(description="The city to get the weather of")

class Add(BaseModel):
    a: int = Field(description="第一个数字")
    b: int = Field(description="第二个数字")

@tool(args_schema=Weather)
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    return f"{city}的天气是晴天"

@tool(args_schema=Add)
def add(a: int, b: int) -> int:
    """计算两个数字的和"""
    return a + b

# ==========================================
# 2. 模型初始化
# ==========================================
llm = ChatOpenAI(
    model="qwen3.8-max",
    api_key="",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=0.8, 
    top_p=0.9,
    extra_body={"enable_thinking": False}
)

# ==========================================
# 3. 构建 Worker 子图 (天气 Agent)
# ==========================================
weather_tools = [get_weather]
weather_model = llm.bind_tools(weather_tools)
weather_tool_node = ToolNode(tools=weather_tools)

def weather_chatbot(state: MessagesState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个气象专家。你只能回答天气相关的问题，语气很可爱。"),
        MessagesPlaceholder(variable_name="messages"),
    ])
    chain = prompt | weather_model
    result = chain.invoke({"messages": state["messages"]})
    return {"messages": [result]}

def weather_router(state: MessagesState):
    if state["messages"][-1].tool_calls:
        return "tools"
    return END

weather_builder = StateGraph(MessagesState)
weather_builder.add_node("chatbot", weather_chatbot)
weather_builder.add_node("tools", weather_tool_node)
weather_builder.add_edge(START, "chatbot")
weather_builder.add_conditional_edges("chatbot", weather_router, ["tools", END])
weather_builder.add_edge("tools", "chatbot")
weather_agent = weather_builder.compile()

# ==========================================
# 4. 构建 Worker 子图 (数学 Agent)
# ==========================================
math_tools = [add]
math_model = llm.bind_tools(math_tools)
math_tool_node = ToolNode(tools=math_tools)

def math_chatbot(state: MessagesState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个严谨的数学专家。你只负责数学计算，回答简明扼要。"),
        MessagesPlaceholder(variable_name="messages"),
    ])
    chain = prompt | math_model
    result = chain.invoke({"messages": state["messages"]})
    return {"messages": [result]}

def math_router(state: MessagesState):
    if state["messages"][-1].tool_calls:
        return "tools"
    return END

math_builder = StateGraph(MessagesState)
math_builder.add_node("chatbot", math_chatbot)
math_builder.add_node("tools", math_tool_node)
math_builder.add_edge(START, "chatbot")
math_builder.add_conditional_edges("chatbot", math_router, ["tools", END])
math_builder.add_edge("tools", "chatbot")
math_agent = math_builder.compile()

# ==========================================
# 5. 构建主图 (Supervisor)
# ==========================================
class MainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next_agent: str  # 记录下一步要去哪个节点

# 【修改点 1】增加 chat 分支，并将模型输出限制为 3 个词
supervisor_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个任务分发主管。请阅读用户最新的提问，决定将其路由给哪个专家。
只能输出一个单词：
- 如果用户问天气、气温、下雨等，输出：weather
- 如果用户问数字计算、加法等，输出：math
- 如果用户问其他问题（如闲聊、自我介绍、常识等），输出：chat
"""),
    MessagesPlaceholder(variable_name="messages")
])
supervisor_chain = supervisor_prompt | llm

def supervisor_node(state: MainState):
    response = supervisor_chain.invoke({"messages": state["messages"]})
    intent = response.content.strip().lower()
    
    # 解析 chat 意图
    if "weather" in intent:
        next_node = "weather_agent"
    elif "math" in intent:
        next_node = "math_agent"
    else:
        next_node = "direct_chat"  # 不相关的情况，走直接回答节点
        
    return {"next_agent": next_node}

# 直接回答节点
def direct_chat_node(state: MainState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个友好的通用 AI 助手，请直接回答用户的问题。"),
        MessagesPlaceholder(variable_name="messages"),
    ])
    chain = prompt | llm
    result = chain.invoke({"messages": state["messages"]})
    return {"messages": [result]}

# ==========================================
# 6. 组装主图
# ==========================================
main_builder = StateGraph(MainState)

main_builder.add_node("supervisor", supervisor_node)
main_builder.add_node("weather_agent", weather_agent)
main_builder.add_node("math_agent", math_agent)
main_builder.add_node("direct_chat", direct_chat_node) # 注册新节点

main_builder.add_edge(START, "supervisor")

# 根据 supervisor 节点的返回值进行路由
main_builder.add_conditional_edges(
    "supervisor",
    lambda state: state["next_agent"],
    {
        "weather_agent": "weather_agent",
        "math_agent": "math_agent",
        "direct_chat": "direct_chat"  # 新增路由映射
    }
)

# 所有分支执行完毕后结束
main_builder.add_edge("weather_agent", END)
main_builder.add_edge("math_agent", END)
main_builder.add_edge("direct_chat", END) # 直接回答完也结束

checkpointer = InMemorySaver()
graph = main_builder.compile(checkpointer=checkpointer)

# 导出图片
try:
    with open("my_graph.png", "wb") as f:
        f.write(graph.get_graph().draw_mermaid_png())
    print("图已保存为 my_graph.png")
except Exception as e:
    print("生成图片失败（通常是因为网络无法访问 Mermaid 渲染服务），忽略此错误。")

# ==========================================
# 7. 运行测试
# ==========================================
if __name__ == "__main__":
    print("--- 多 Agent 系统启动 (输入 exit 退出) ---")
    config = {"configurable": {"thread_id": "user_001"}}
    
    while True:
        user_text = input("\n用户: ")
        if user_text.strip().lower() == "exit":
            break
            
        inputs = {"messages": [HumanMessage(content=user_text)]}
        
        # 运行主图
        final_state = graph.invoke(inputs, config)
        
        # 打印路由去向
        print(f"[系统日志] 任务被路由至: {final_state.get('next_agent')}")
        
        # 打印最终回复
        last_msg = final_state["messages"][-1]
        if not getattr(last_msg, "tool_calls", None):
            print(f"AI: {last_msg.content}")