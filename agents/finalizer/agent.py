from __future__ import annotations

import time

from agents.state import TravelState


async def finalizer_node(state: TravelState) -> dict:
    """
    Build a stable, presentation-ready final output payload.

    Keeps frontend thin by centralizing response shaping in the graph.
    """
    t0 = time.monotonic()
    agent_name = "finalizer"

    status = _normalize_status(state)
    destination = _resolve_destination(state)

    final_output = {
        "session_id": state.get("session_id"),
        "status": status,
        "destination": destination,
        "needs_clarification": bool(state.get("needs_clarification")),
        "clarification_questions": state.get("clarification_questions", []),
        "destination_info": state.get("destination_info"),
        "flight_results": state.get("flight_results"),
        "hotel_results": state.get("hotel_results"),
        "experience_results": state.get("experience_results", []),
        "budget_analysis": state.get("budget_analysis"),
        "itinerary": state.get("itinerary"),
        "validation_result": state.get("validation_result"),
        "booking_result": state.get("booking_result"),
        "errors": state.get("errors", []),
        "agent_timings": state.get("agent_timings", {}),
    }

    duration_ms = round((time.monotonic() - t0) * 1000)
    timings = dict(state.get("agent_timings", {}))
    timings[agent_name] = duration_ms

    return {
        "status": status,
        "final_output": final_output,
        "agent_timings": timings,
    }


def _normalize_status(state: TravelState) -> str:
    raw = str(state.get("status") or "running")
    if raw == "completed":
        raw = "complete"

    if state.get("needs_clarification"):
        return "needs_clarification"

    terminal = {"complete", "failed", "paused_hitl", "rejected", "needs_clarification"}
    if raw in terminal:
        return raw

    return "complete"


def _resolve_destination(state: TravelState) -> str:
    destination_info = state.get("destination_info") or {}
    constraints = state.get("constraints") or {}
    itinerary = state.get("itinerary") or {}

    return (
        destination_info.get("city")
        or destination_info.get("destination")
        or itinerary.get("destination")
        or (constraints.get("destinations") or [""])[0]
        or constraints.get("destination", "")
    )
