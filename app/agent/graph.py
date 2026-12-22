"""LangGraph agent — stateful, multi-step research workflow."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph

from app.agent.tools import TOOLS
from app.llm import build_llm
from app.rag.retrieval import retrieve_and_format

_TOOLS_BY_NAME = {t.name: t for t in TOOLS}

class AgentState(TypedDict):
    """Defines a structure for holding the state of an agent. This structure contains a list of messages, a string for context, and a list of tools that have been used. The messages field is annotated with add_messages."""
    messages: Annotated[list, add_messages]
    context: str
    sources: list[dict]
    tools_used: list[str]


def retrieve_node(state: AgentState) -> dict:
    """Retrieve relevant document chunks for the user's question."""
    last_message = state["messages"][-1]
    question = last_message.content
    context, sources = retrieve_and_format(question)
    return {"context": context, "sources": sources}


def agent_node(state: AgentState) -> dict:
    """Call the LLM with tools bound, passing retrieved context."""
    llm_with_tools = build_llm().bind_tools(TOOLS)

    context = state.get("context", "No context available.")
    system_msg = SystemMessage(content=(
        "You are a research assistant. Answer questions using the provided "
        "context and tools. Always cite sources when using document context.\n\n"
        f"Retrieved Context:\n{context}"
    ))

    messages = [system_msg] + list(state["messages"])
    response = llm_with_tools.invoke(messages)

    tools_used = list(state.get("tools_used", []))
    tools_used.extend(tc["name"] for tc in response.tool_calls)

    return {"messages": [response], "tools_used": tools_used}


def tool_node(state: AgentState) -> dict:
    """Execute any tool calls from the last LLM response."""
    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        # Errors go back to the model as the tool's output so it can recover,
        # instead of a hallucinated tool name or a failing tool aborting /ask.
        tool_fn = _TOOLS_BY_NAME.get(tool_call["name"])
        if tool_fn is None:
            result = f"Error: unknown tool '{tool_call['name']}'. Available: {', '.join(_TOOLS_BY_NAME)}"
        else:
            try:
                result = tool_fn.invoke(tool_call["args"])
            except Exception as e:
                result = f"Error running {tool_call['name']}: {e}"
        tool_results.append(
            ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        )

    return {"messages": tool_results}


def should_continue(state: AgentState) -> Literal["use_tool", "__end__"]:
    """Decide whether to execute tools or finish."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "use_tool"
    return "__end__"


def create_agent(checkpointer: MemorySaver | None = None) -> CompiledStateGraph:
    """Build and compile the LangGraph agent with optional checkpoint memory."""
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("agent", agent_node)
    graph.add_node("use_tool", tool_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("use_tool", "agent")

    return graph.compile(checkpointer=checkpointer)


_memory = MemorySaver()
_agent: CompiledStateGraph | None = None


def get_agent() -> CompiledStateGraph:
    """Return a cached compiled agent with active thread checkpointer."""
    global _agent
    if _agent is None:
        _agent = create_agent(checkpointer=_memory)
    return _agent
