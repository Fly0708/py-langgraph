from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, NotRequired


class State(TypedDict):
    topic: NotRequired[str]
    joke: NotRequired[str]


def generate_topic(state: State):
    return {"topic": "socks in the dryer"}


def write_joke(state: State):
    return {"joke": f"Write a joke about {state['topic']}"}


graph = (
    StateGraph(State)
    .add_node("generate_topic", generate_topic)
    .add_node("write_joke", write_joke)
    .add_edge(START, "generate_topic")
    .add_edge("generate_topic", "write_joke")
    .add_edge("write_joke", END)
    .compile(checkpointer=InMemorySaver())
)

config = {"configurable": {"thread_id": str(uuid7())}}

# 第一次正常执行
result = graph.invoke({}, config)
print(result)
# {'topic': 'socks in the dryer', 'joke': 'Write a joke about socks in the dryer'}

print('*' * 100)
history = list(graph.get_state_history(config))

before_write_joke = next(
    s for s in history
    if s.next == ("write_joke",)
)


fork_config = graph.update_state(
    before_write_joke.config,
    values={"topic": "chickens"},
    as_node="generate_topic",
)

fork_result = graph.invoke(None, fork_config)
print(fork_result)

print('*' * 100)

for it in graph.get_state_history(config):
    print(it)











