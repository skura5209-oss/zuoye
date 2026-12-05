"""LangGraph SQL 查询工具，流程与架构图一致：
用户问题 → ①意图/权限校验 → ②Schema 检索 → ③SQL 生成 → ④多层 SQL 校验
        → ⑤EXPLAIN + 执行 → ⑥结果校验 → ⑦自然语言回答
④失败或⑥空/异常时回到③重试，超过 MAX_RETRY 次后直接返回失败说明。
"""
import json
import re
import sqlite3
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

BASE_DIR = Path(__file__).resolve().parent
MAX_RETRY = 3  # 生成 / 校验失败时的最大尝试次数

# 接入大模型（OpenAI 兼容接口）
llm = ChatOpenAI(
    model="qwen3.8-max",
    api_key="",  # 填入 API Key
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=0.8,
    top_p=0.9,
    extra_body={"enable_thinking": False},
)

# 演示数据库（内存库）
conn = sqlite3.connect(":memory:", check_same_thread=False)
conn.executescript("""
CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE employees (
    id INTEGER PRIMARY KEY, name TEXT, department_id INTEGER,
    position TEXT, salary REAL
);
INSERT INTO departments VALUES (1, '研发部'), (2, '销售部'), (3, '财务部');
INSERT INTO employees VALUES
    (1, '张伟', 1, '后端工程师', 28000), (2, '李娜', 1, '前端工程师', 24000),
    (3, '王强', 1, '测试工程师', 19500), (4, '刘洋', 2, '销售经理', 22000),
    (5, '陈静', 2, '销售专员', 13000), (6, '赵敏', 2, '销售专员', 14500),
    (7, '孙磊', 3, '财务主管', 21000), (8, '周芳', 3, '会计', 12500);
""")


class State(TypedDict, total=False):
    question: str
    ok: bool
    schema: str
    sql: str
    cols: list[str]
    rows: list[tuple]
    error: str
    answer: str
    tries: int


# ① 意图/权限校验：只放行只读问题
def intent_check(state: State) -> dict:
    bad = re.search(
        r"删除|清空|修改|更新|插入|新增|drop|delete|update|insert|alter",
        state["question"], re.I,
    )
    if bad:
        return {"ok": False, "answer": f"仅支持只读查询，无法执行“{bad.group(0)}”。"}
    # 重置本轮状态，避免同一 thread_id 下重试次数 / 结果串用
    return {"ok": True, "tries": 0, "sql": "", "cols": [], "rows": [],
            "error": "", "answer": ""}


# ② Schema 检索：读取所有表和字段
def retrieve_schema(state: State) -> dict:
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    schema = "\n".join(
        f"表 {t}({', '.join(c[1] for c in conn.execute(f'PRAGMA table_info({t})'))})"
        for t in tables
    )
    return {"schema": schema}


# ③ SQL 生成：把上一次 SQL 与失败原因作为反馈
def generate_sql(state: State) -> dict:
    prompt = (
        "你是 SQLite 专家。根据表结构和问题，只输出一条只读 SELECT，"
        "必须带 LIMIT 100。\n"
        f"表结构：\n{state['schema']}\n问题：{state['question']}"
    )
    if state.get("error"):
        prompt += (
            f"\n上一次 SQL：{state.get('sql', '')}"
            f"\n失败原因：{state['error']}\n请修正后重新生成。"
        )
    text = llm.invoke([HumanMessage(content=prompt)]).content
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return {
        "sql": (match.group(1) if match else text).strip(),
        "tries": state.get("tries", 0) + 1,
        "cols": [],  # 清空上一轮结果，避免复用陈旧数据
        "rows": [],
        "error": "",
    }


# ④ 多层 SQL 校验：只读 / 危险关键字 / 自动 LIMIT / EXPLAIN 语法与表字段校验
def validate_sql(state: State) -> dict:
    sql = state["sql"].strip().rstrip(";")
    errors = []
    if not re.match(r"^(select|with)\b", sql, re.I):
        errors.append("只允许 SELECT/WITH 查询")
    if re.search(r"\b(insert|update|delete|drop|alter|create|pragma|attach)\b",
                 sql, re.I):
        errors.append("包含危险关键字")
    if not re.search(r"\blimit\b", sql, re.I):
        sql += " LIMIT 100"
    if not errors:
        try:
            conn.execute("EXPLAIN " + sql)  # 编译校验语法、表名、字段名
        except sqlite3.Error as exc:
            errors.append(f"语法/表字段校验失败：{exc}")
    return {"sql": sql, "error": "；".join(errors)}


# ⑤ EXPLAIN + 执行：先看执行计划，再取结果
def explain_execute(state: State) -> dict:
    try:
        conn.execute("EXPLAIN QUERY PLAN " + state["sql"])
        cursor = conn.execute(state["sql"])
        return {
            "cols": [d[0] for d in cursor.description],
            "rows": cursor.fetchmany(100),
            "error": "",
        }
    except sqlite3.Error as exc:
        return {"cols": [], "rows": [], "error": f"执行失败：{exc}"}


# ⑥ 结果校验：空结果 / 异常视为失败
def validate_result(state: State) -> dict:
    if not state.get("rows"):
        return {"error": "查询结果为空，请调整查询条件或 SQL"}
    return {"error": ""}


# ⑦ 自然语言回答：只依据查询结果总结，失败时说明原因
def natural_answer(state: State) -> dict:
    if state.get("error"):
        return {"answer": f"未能完成查询：{state['error']}"}
    data = json.dumps({"cols": state["cols"], "rows": state["rows"]},
                      ensure_ascii=False)
    prompt = (
        "请用中文简洁回答用户问题，只依据查询结果，不要编造。\n"
        f"问题：{state['question']}\n结果：{data}"
    )
    return {"answer": llm.invoke([HumanMessage(content=prompt)]).content}


# 条件路由
def after_intent(state: State) -> str:
    return "schema" if state.get("ok") else "end"


def can_retry(state: State) -> bool:
    return state.get("tries", 0) < MAX_RETRY


def after_validate(state: State) -> str:
    if not state.get("error"):
        return "execute"
    return "generate" if can_retry(state) else "answer"


def after_result(state: State) -> str:
    if not state.get("error"):
        return "answer"
    return "generate" if can_retry(state) else "answer"


# 组装 LangGraph：节点与流程图一一对应
builder = StateGraph(State)
builder.add_node("intent", intent_check)
builder.add_node("schema", retrieve_schema)
builder.add_node("generate", generate_sql)
builder.add_node("validate", validate_sql)
builder.add_node("execute", explain_execute)
builder.add_node("result", validate_result)
builder.add_node("answer", natural_answer)

builder.add_edge(START, "intent")
builder.add_conditional_edges("intent", after_intent,
                              {"schema": "schema", "end": END})
builder.add_edge("schema", "generate")
builder.add_edge("generate", "validate")
builder.add_conditional_edges("validate", after_validate,
                              {"execute": "execute", "generate": "generate",
                               "answer": "answer"})
builder.add_edge("execute", "result")
builder.add_conditional_edges("result", after_result,
                              {"answer": "answer", "generate": "generate"})
builder.add_edge("answer", END)

graph = builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    # 可选：导出流程图（需要联网访问 Mermaid 渲染服务）
    try:
        (BASE_DIR / "my_graph1.png").write_bytes(
            graph.get_graph().draw_mermaid_png())
        print("图已保存为 my_graph1.png")
    except Exception:
        print("生成图片失败（通常是网络无法访问 Mermaid 渲染服务），已跳过。")

    print("SQL 查询助手已启动，输入问题开始查询（exit / quit / 退出 结束）")
    config = {"configurable": {"thread_id": "demo"}}
    while True:
        try:
            question = input("\n请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q", "退出"}:
            print("已退出。")
            break
        try:
            state = graph.invoke({"question": question}, config=config)
            print(state["answer"])
        except Exception as exc:
            print(f"查询失败：{exc}")
