"""观察 subgraph 发生 interrupt 时，父图和子图各自保存了什么 state。"""

from pprint import pformat
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, StateSnapshot, interrupt
from typing_extensions import TypedDict


class ParentState(TypedDict):
    # 父图与子图共享的字段
    request: str
    final_result: str

    # 只有父图关心的字段
    parent_status: str


class ApprovalState(TypedDict):
    # 与父图同名，因此可以在父图和子图之间传递
    request: str
    final_result: str

    # 子图私有字段，不会出现在 ParentState 中
    child_draft: str
    child_status: str
    human_decision: str


def prepare_draft(state: ApprovalState) -> dict[str, str]:
    return {
        "child_draft": f"准备执行：{state['request']}",
        "child_status": "waiting_for_human",
    }


def ask_human(state: ApprovalState) -> dict[str, str]:
    # 第一次执行到这里时，interrupt() 会暂停整个父图。
    # 恢复后，这个节点会从头再次执行，interrupt() 的返回值就是 resume 的值。
    decision = interrupt(
        {
            "question": "是否批准这个方案？",
            "draft": state["child_draft"],
            "child_status": state["child_status"],
        }
    )
    return {
        "human_decision": str(decision),
        "child_status": "human_replied",
    }


def finish_approval(state: ApprovalState) -> dict[str, str]:
    return {
        "final_result": (
            f"方案：{state['child_draft']}；人工决定：{state['human_decision']}"
        ),
        "child_status": "done",
    }


approval_builder = StateGraph(ApprovalState)
approval_builder.add_node("prepare_draft", prepare_draft)
approval_builder.add_node("ask_human", ask_human)
approval_builder.add_node("finish_approval", finish_approval)
approval_builder.add_edge(START, "prepare_draft")
approval_builder.add_edge("prepare_draft", "ask_human")
approval_builder.add_edge("ask_human", "finish_approval")
approval_builder.add_edge("finish_approval", END)

# 子图不单独设置 checkpointer；作为父图节点运行时会继承父图的 checkpointer。
approval_subgraph = approval_builder.compile()


def prepare_parent(_: ParentState) -> dict[str, str]:
    return {"parent_status": "subgraph_running"}


def finish_parent(_: ParentState) -> dict[str, str]:
    return {"parent_status": "done"}


parent_builder = StateGraph(ParentState)
parent_builder.add_node("prepare_parent", prepare_parent)
parent_builder.add_node("approval_subgraph", approval_subgraph)
parent_builder.add_node("finish_parent", finish_parent)
parent_builder.add_edge(START, "prepare_parent")
parent_builder.add_edge("prepare_parent", "approval_subgraph")
parent_builder.add_edge("approval_subgraph", "finish_parent")
parent_builder.add_edge("finish_parent", END)

graph = parent_builder.compile(checkpointer=InMemorySaver())


def interrupt_values(items: tuple[Any, ...]) -> list[dict[str, Any]]:
    return [{"id": item.id, "value": item.value} for item in items]


def print_snapshot(snapshot: StateSnapshot, indent: int = 0) -> None:
    """递归打印 StateSnapshot；subgraphs=True 时 task.state 会变成子图快照。"""
    prefix = " " * indent
    configurable = snapshot.config.get("configurable", {})
    print(f"{prefix}checkpoint_ns = {configurable.get('checkpoint_ns', '<parent>')!r}")
    print(f"{prefix}values = {pformat(snapshot.values, sort_dicts=False)}")
    print(f"{prefix}next = {snapshot.next}")
    print(f"{prefix}interrupts = {pformat(interrupt_values(snapshot.interrupts))}")

    for task in snapshot.tasks:
        print(f"{prefix}task = {task.name!r}")
        print(f"{prefix}  task.interrupts = {pformat(interrupt_values(task.interrupts))}")
        if isinstance(task.state, StateSnapshot):
            print(f"{prefix}  task.state -> 子图 StateSnapshot:")
            print_snapshot(task.state, indent + 4)
        elif task.state is not None:
            # 普通 get_state() 只给出用于定位子图 checkpoint 的 config。
            child_config = task.state.get("configurable", {})
            print(
                f"{prefix}  task.state -> 子图 config: "
                f"checkpoint_ns={child_config.get('checkpoint_ns')!r}"
            )


if __name__ == "__main__":
    config: RunnableConfig = {
        "configurable": {"thread_id": "subgraph-interrupt-demo"}
    }

    print("\n1. 首次运行：执行到子图 interrupt 后暂停")
    interrupted_result = graph.invoke(
        {
            "request": "发布 v2.0",
            "final_result": "",
            "parent_status": "created",
        },
        config,
    )
    print("invoke 返回值 =", pformat(interrupted_result, sort_dicts=False))

    print("\n2. 普通 get_state()：只能直接看到父图 state")
    print_snapshot(graph.get_state(config))

    print("\n3. get_state(subgraphs=True)：展开后可以看到子图私有 state")
    print_snapshot(graph.get_state(config, subgraphs=True))

    print("\n4. 用 Command(resume=...) 恢复整个图")
    final_result = graph.invoke(Command(resume="approve"), config)
    print("最终结果 =", pformat(final_result, sort_dicts=False))

    print("\n5. 完成后的父图 state")
    print_snapshot(graph.get_state(config, subgraphs=True))
