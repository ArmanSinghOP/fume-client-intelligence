from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from graph.state import GraphState
from graph.nodes import (
    parse_conversation,
    extract_daily_facts,
    compute_coverage,
    infer_weekly_summary,
    flag_risks,
    build_final_report,
)

def human_review_node(state: GraphState) -> dict:
    decision = interrupt({
        "message": "Report ready for human review.",
        "final_report": state["final_report"].model_dump(),
    })
    return {"human_review_decision": decision}

def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("parse_conversation", parse_conversation)
    graph.add_node("extract_daily_facts", extract_daily_facts)
    graph.add_node("compute_coverage", compute_coverage)
    graph.add_node("infer_weekly_summary", infer_weekly_summary)
    graph.add_node("flag_risks", flag_risks)
    graph.add_node("build_final_report", build_final_report)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "parse_conversation")
    graph.add_edge("parse_conversation", "extract_daily_facts")
    graph.add_edge("extract_daily_facts", "compute_coverage")
    graph.add_edge("compute_coverage", "infer_weekly_summary")
    graph.add_edge("infer_weekly_summary", "flag_risks")
    graph.add_edge("flag_risks", "build_final_report")
    graph.add_edge("build_final_report", "human_review")
    graph.add_edge("human_review", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)
