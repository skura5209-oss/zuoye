from dataclasses import replace
from typing import Callable, Literal, NotRequired

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    ModelRequest,
    ModelResponse,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from pydantic import BaseModel, Field
from langgraph.prebuilt import ToolRuntime

import os
from dotenv import load_dotenv

load_dotenv("/teacher_data/wtb/教学文档/大模型教学文档/.env")

api_key = os.getenv("API_KEY")

ds_model = ChatOpenAI(
    model="deepseek-flash",
    api_key="",
    base_url="https://api.deepseek.com",
)

# 备用模型：本地 Ollama（OpenAI 兼容接口），主模型不可用时降级
backup_model = ChatOpenAI(
    model="qwen3.5:9b",
    base_url="http://localhost:11434/v1",
    api_key="111",
)

RETRY_TIMES = 3


@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """模型调用失败时最多重试 3 次，最后一次仍失败就交给外层。"""
    for attempt in range(1, RETRY_TIMES + 1):
        try:
            return handler(request)
        except Exception as exc:
            if attempt == RETRY_TIMES:
                raise
            print(f"[model retry] 第 {attempt} 次失败：{exc}")


@wrap_model_call
def fallback_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """主模型重试仍失败时，降级到备用模型。"""
    try:
        return handler(request)
    except Exception as exc:
        print(f"[model fallback] 主模型失败，切换到备用模型：{exc}")
        return handler(request.override(model=backup_model))


@wrap_model_call
def rewrite_response(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """重写响应：去掉最终答复的首尾空白；最终答复为空时补一句提示。"""
    response = handler(request)
    messages = list(response.result)
    if not messages:
        return response

    last = messages[-1]
    if not isinstance(last, AIMessage) or last.tool_calls or not isinstance(last.content, str):
        return response

    rewritten = last.content.strip() or "模型没有返回内容，请根据已有任务结果继续。"
    if rewritten == last.content:
        return response

    messages[-1] = last.model_copy(update={"content": rewritten})
    return ModelResponse(result=messages, structured_response=response.structured_response)


PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


SUB_SYSTEM = "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。"


@wrap_tool_call
def log_subagent_tool(request: ToolCallRequest, handler):
    """从智能体的工具调用由中间件打印，不用再事后回放消息。"""
    print(f"  [sub] {request.tool_call['name']}: {request.tool_call['args']}")
    return handler(request)


worker_agent = create_agent(
    model=ds_model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
    middleware=[fallback_model, retry_model, rewrite_response, log_subagent_tool],
)


class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    update = {"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update}
    return Command(update=update)


@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"Error: {exc}", tool_call_id)
    board = render_todos(validated)
    return _reply(board, tool_call_id, todos=validated, rounds_since_todo=0)


def _final_text(messages: list) -> str:
    """子智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。"""
    tool_call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return _reply("Error: prompt is required", tool_call_id)
    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if len(running) != 1:
        if not running:
            return _reply("没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。", tool_call_id)
        return _reply("in_progress 的任务超过一个，无法执行。", tool_call_id)

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    print("[Subagent done]")
    return _reply(_final_text(result["messages"]), tool_call_id)


class DuoState(AgentState):
    """在默认消息状态上增加任务列表和轮次计数。"""

    todos: NotRequired[list[dict]]
    rounds_since_todo: NotRequired[int]


MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""


@dynamic_prompt
def master_prompt(request: ModelRequest) -> str:
    """每次调用模型前，把当前任务列表拼进系统提示词。"""
    base = request.system_prompt or MASTER_PROMPT
    todos = request.state.get("todos") or []
    return f"{base}\n\n当前任务列表：\n{render_todos(todos)}"


@wrap_tool_call(state_schema=DuoState)
def track_rounds(request: ToolCallRequest, handler) -> ToolMessage | Command:
    """执行工具。连续 3 轮没有 todo_write 时，在工具结果后追加提醒。"""
    result = handler(request)
    if request.tool_call["name"] == "todo_write":
        return result

    rounds = (request.state.get("rounds_since_todo") or 0) + 1
    reminder = None
    if rounds >= 3:
        reminder = HumanMessage(content="<reminder>Update your todos.</reminder>")
        rounds = 0

    if isinstance(result, Command):
        update = dict(result.update or {})
        messages = list(update.get("messages") or [])
        if reminder:
            messages.append(reminder)
        update["messages"] = messages
        update["rounds_since_todo"] = rounds
        return replace(result, update=update)

    messages = [result]
    if reminder:
        messages.append(reminder)
    return Command(update={"messages": messages, "rounds_since_todo": rounds})


master_agent = create_agent(
    model=ds_model,
    tools=[todo_write, task],
    system_prompt=MASTER_PROMPT,
    state_schema=DuoState,
    middleware=[master_prompt, fallback_model, retry_model, rewrite_response, track_rounds],
)


def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")


if __name__ == "__main__":
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    for event in master_agent.stream(
        {
            "messages": [HumanMessage(content=question)],
            "todos": [],
            "rounds_since_todo": 0,
        },
        stream_mode="updates",
    ):
        for node, update in event.items():
            print(f"\n[{node}]")
            parts = update if isinstance(update, list) else [update]
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if "todos" in part:
                    print(render_todos(part["todos"]))
                for message in part.get("messages") or []:
                    _show(message)
