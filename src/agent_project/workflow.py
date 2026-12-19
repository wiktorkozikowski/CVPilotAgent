"""Bounded LangGraph search. Only server-resolved offer IDs can reach the UI."""

from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from agent_project.agent import MAX_RUN_COST_USD, MAX_STEPS
from agent_project.judge import best_fits, rate_offers, summary
from agent_project.llm import bounded_run
from agent_project.models import OfferMatch
from agent_project.tracing import append_trace


class Route(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["answer", "search_again", "ask_user", "missing_evidence"]
    query: str = Field(default="", max_length=200)
    clarify: Literal["role", "location", "skills"] = "role"
    citations: list[str] = Field(default_factory=list, max_length=8)


QUESTIONS = {
    "role": "Which job title should I search for?",
    "location": "Which city or remote arrangement should I look for?",
    "skills": "Which technical skills are essential?",
}


class State(TypedDict, total=False):
    query: str
    matches: list[OfferMatch]
    rated: dict
    decision: str
    answer: str
    attempts: int
    selected: list


@bounded_run
def search_graph(client, profile, db, limit, trace: Path, question="", pool=40):
    steps = 0
    spent = 0.0
    routes = []

    class Reviewer:
        def complete(self, messages, tools):
            nonlocal steps, spent
            if steps >= MAX_STEPS:
                append_trace(trace, "step_limit", {"max_steps": MAX_STEPS})
                raise RuntimeError("Step limit reached (12 model steps)")
            steps += 1
            reply = client.complete(messages, tools)
            spent += reply.get("usage", {}).get("cost") or 0
            return reply

    def retrieve(state):
        query = state["query"]
        if not query and not profile.skills and not profile.target_roles:
            return {"matches": [], "decision": "ask_user", "answer": QUESTIONS["role"]}
        matches = db.match_profile(profile, pool, query or None)
        append_trace(
            trace, "retrieval", {"query": query, "ids": [m.offer.id for m in matches]}
        )
        return {"matches": matches, "attempts": state.get("attempts", 0) + 1}

    def review(state):
        if state.get("decision") == "ask_user":
            return {"decision": "ask_user"}
        routes.clear()
        matches = state["matches"]
        rated = rate_offers(
            Reviewer(),
            profile,
            matches,
            db,
            trace,
            MAX_RUN_COST_USD - spent,
            question=question,
            routes=routes,
            route_schema=Route.model_json_schema(),
        )
        approved = set()
        retry = ""
        for call, batch in routes:
            try:
                route = Route.model_validate(call)
            except ValueError:
                continue
            if route.decision == "ask_user":
                return {"decision": "ask_user", "answer": QUESTIONS[route.clarify]}
            if route.decision == "search_again":
                retry = route.query.strip()
            if route.decision == "answer":
                refs = {f"o{i}": m.offer.id for i, m in enumerate(batch, 1)}
                if not set(route.citations) <= refs.keys():
                    append_trace(trace, "invalid_citation", {"step": steps})
                    continue
                approved.update(refs[c] for c in route.citations)
        if question or routes:
            rated = {k: v for k, v in rated.items() if k in approved}
        if rated:
            return {"decision": "answer", "rated": rated}
        if (
            retry
            and retry != state["query"]
            and state["attempts"] < 2
            and steps < MAX_STEPS
        ):
            return {"decision": "search_again", "query": retry}
        message = "No retrieved offer provides enough evidence for this request."
        if matches and not routes and not question:
            message = summary(matches, {}, 0)
        return {"decision": "missing_evidence", "answer": message}

    def finish(state):
        selected = []
        answer = state.get("answer", "")
        if state["decision"] == "answer":
            selected = best_fits(state["matches"], state["rated"], limit)
            answer = summary(state["matches"], state["rated"], len(selected))
        ids = [m.offer.id for m, _ in selected]
        if not set(ids) <= {m.offer.id for m in state["matches"]}:
            raise RuntimeError("Unverified offer citation")
        append_trace(
            trace,
            "search_result",
            {"decision": state["decision"], "ids": ids, "steps": steps, "cost": spent},
        )
        return {"selected": selected, "answer": answer}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("review", review)
    graph.add_node("finish", finish)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "review")
    graph.add_conditional_edges(
        "review",
        lambda s: s["decision"],
        {
            "search_again": "retrieve",
            "answer": "finish",
            "ask_user": "finish",
            "missing_evidence": "finish",
        },
    )
    graph.add_edge("finish", END)
    return graph.compile().invoke({"query": question})
