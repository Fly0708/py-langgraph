from operator import add
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class State(TypedDict):
    foo: str
    bar: Annotated[list[str], add]


def node_a(state: State):
    return {"foo": "a", "bar": ["a"]}


def node_b(state: State):
    return {"foo": "b", "bar": ["b"]}


workflow = StateGraph(State)
workflow.add_node(node_a)
workflow.add_node(node_b)
workflow.add_edge(START, "node_a")
workflow.add_edge("node_a", "node_b")
workflow.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = workflow.compile(checkpointer=checkpointer)

config: RunnableConfig = {"configurable": {"thread_id": "1"}}
graph.invoke({"foo": "", "bar": []}, config)

step1_checkpoint_id = None

histories = graph.get_state_history(config)
for history in histories:
    if history.metadata.get('step', None) == 1:
        step1_checkpoint_id = history.config.get('configurable' , {}).get('checkpoint_id')
    print(history)

print('**' * 100)
print(graph.get_state({"configurable": {"thread_id": "1", 'checkpoint_id': step1_checkpoint_id}}))
