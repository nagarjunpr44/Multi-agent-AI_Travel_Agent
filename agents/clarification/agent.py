from __future__ import annotations

import time

from agents.error_utils import make_error_record
from agents.state import TravelState


async def clarification_node(state: TravelState) -> dict:
    """
    Clarification gate between supervisor and parallel fan-out.

    If core planning inputs are missing, stop early with explicit
    clarification questions instead of running expensive downstream agents.
    """
    t0 = time.monotonic()
    agent_name = "clarification"

    constraints = state.get("constraints", {}) or {}
    questions = _build_clarification_questions(constraints)

    duration_ms = round((time.monotonic() - t0) * 1000)
    timings = dict(state.get("agent_timings", {}))
    timings[agent_name] = duration_ms

    if questions:
        return {
            "needs_clarification": True,
            "clarification_questions": questions,
            "status": "needs_clarification",
            "errors": [
                make_error_record(
                    source="clarification_node",
                    code="INPUT_INCOMPLETE",
                    message="Trip request is missing required planning inputs.",
                    recoverable=True,
                    details={"questions": questions},
                )
            ],
            "agent_timings": timings,
        }

    return {
        "needs_clarification": False,
        "clarification_questions": [],
        "agent_timings": timings,
    }


def _build_clarification_questions(constraints: dict) -> list[str]:
    questions: list[str] = []

    destinations = constraints.get("destinations") or []
    if not destinations and not constraints.get("destination"):
        questions.append("Which destination are you planning to visit?")

    has_dates = bool(constraints.get("departure_date") and constraints.get("return_date"))
    has_duration = bool(constraints.get("duration_days"))
    if not has_dates and not has_duration:
        questions.append("What are your travel dates, or how many days should the trip be?")

    if constraints.get("budget_usd") in (None, "", 0):
        questions.append("What is your total budget (USD) for this trip?")

    return questions
