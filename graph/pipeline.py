import os, sys, time
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dotenv import load_dotenv
from pathlib import Path
from typing import TypedDict, Optional, List
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")
try:
    import streamlit as st
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

class GraphState(TypedDict):
    question: str
    intent: str
    sql_answer: Optional[str]
    rag_answer: Optional[str]
    dq_report: Optional[str]
    final_answer: Optional[str]
    errors: Optional[List[str]]

def _record_error(errors: List[str], label: str, message: str) -> None:
    print(f"❌ {label}: {message}", flush=True)
    errors.append(f"{label}: {message}")

def supervisor_node(state: GraphState) -> GraphState:
    errors = list(state.get("errors") or [])
    for attempt in range(3):
        try:
            llm = ChatGroq(
                model="llama-3.1-8b-instant",
                temperature=0,
                api_key=os.getenv("GROQ_API_KEY")
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", """Classify the question. Reply with ONE word only: sql, rag, or both

sql → needs live data (counts, values, highest, lowest, average, how many, which sensor)
rag → needs documentation (thresholds, protocols, rules, procedures, why inactive)
both → needs live data AND documentation (summarize + protocol, compare data with rules)

Examples:
"How many anomalies?" → sql
"What is voltage threshold?" → rag
"Which sensor is inactive and why?" → rag
"Summarize anomaly situation and protocol" → both
"Which location has most anomalies?" → sql
"What is the average temperature?" → sql"""),
                ("human", "{question}")
            ])
            chain = prompt | llm
            response = chain.invoke({"question": state["question"]})
            intent = response.content.strip().lower().strip(".")
            if intent not in ["sql", "rag", "both"]:
                intent = "both"
            print(f"\n🧠 Supervisor → [{intent.upper()}]\n", flush=True)
            time.sleep(0.3)
            return {**state, "intent": intent, "errors": errors}
        except Exception as e:
            err = str(e)
            if "429" in err or "rate limit" in err.lower():
                wait = (attempt + 1) * 15
                print(f"⏳ Supervisor rate limit. Waiting {wait}s...", flush=True)
                time.sleep(wait)
            else:
                _record_error(errors, "Supervisor error", err[:200])
                return {**state, "intent": "both", "errors": errors}
    _record_error(errors, "Supervisor error", "rate limit after 3 retries")
    return {**state, "intent": "both", "errors": errors}

def sql_node(state: GraphState) -> GraphState:
    print("\n🗄️  SQL Agent querying...\n", flush=True)
    from agents.sql_agent import get_sql_answer
    errors = list(state.get("errors") or [])
    result = get_sql_answer(state["question"])
    if "SQL_FAILED" in result:
        _record_error(errors, "SQL Agent", result)
        return {**state, "sql_answer": None, "errors": errors}
    return {**state, "sql_answer": result, "errors": errors}

def rag_node(state: GraphState) -> GraphState:
    print("\n📄 RAG Agent searching docs...\n", flush=True)
    from agents.rag_agent import get_rag_answer
    errors = list(state.get("errors") or [])
    result = get_rag_answer(state["question"])
    if "RAG_FAILED" in result:
        _record_error(errors, "RAG Agent", result)
        return {**state, "rag_answer": None, "errors": errors}
    return {**state, "rag_answer": result, "errors": errors}

def both_node(state: GraphState) -> GraphState:
    """Runs SQL + RAG sequentially for 'both' intent"""
    print("\n🔄 BOTH: Running SQL + RAG...\n", flush=True)
    from agents.sql_agent import get_sql_answer
    from agents.rag_agent import get_rag_answer
    errors = list(state.get("errors") or [])

    sql_result = get_sql_answer(state["question"])
    if "SQL_FAILED" in sql_result:
        _record_error(errors, "SQL Agent", sql_result)
        sql_answer = None
    else:
        sql_answer = sql_result

    rag_result = get_rag_answer(state["question"])
    if "RAG_FAILED" in rag_result:
        _record_error(errors, "RAG Agent", rag_result)
        rag_answer = None
    else:
        rag_answer = rag_result

    return {**state, "sql_answer": sql_answer, "rag_answer": rag_answer, "errors": errors}

def dq_node(state: GraphState) -> GraphState:
    print("\n🔍 DQ Agent checking...\n")
    from agents.dq_agent import run_dq_check
    result = run_dq_check(state.get("sql_answer") or "")
    return {**state, "dq_report": result}

def report_node(state: GraphState) -> GraphState:
    print("\n📋 Report Agent writing...\n")
    from agents.report_agent import generate_report
    result = generate_report(
        question=state["question"],
        sql_answer=state.get("sql_answer"),
        rag_answer=state.get("rag_answer"),
        dq_report=state.get("dq_report")
    )
    return {**state, "final_answer": result}

def route_after_supervisor(state: GraphState) -> str:
    return state["intent"]

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("sql", sql_node)
    graph.add_node("rag", rag_node)
    graph.add_node("both", both_node)
    graph.add_node("dq", dq_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("supervisor")

    graph.add_conditional_edges("supervisor", route_after_supervisor, {
        "sql": "sql",
        "rag": "rag",
        "both": "both"
    })

    graph.add_edge("sql", "dq")
    graph.add_edge("both", "dq")
    graph.add_edge("dq", "report")
    graph.add_edge("rag", "report")
    graph.add_edge("report", END)

    return graph.compile()
