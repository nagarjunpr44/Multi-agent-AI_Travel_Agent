from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agents.error_utils import make_error_record
from agents.llm_factory import get_llm_for_agent
from agents.state import TravelState
from prompts.loader import get_prompt
from schemas.budget import BudgetAnalysis, BudgetTier, CostLineItem
from tools.registry import ToolRegistry


async def budget_node(state: TravelState) -> dict:
    """
    Budget Agent: synthesizes cost data from flights, hotels, and experiences
    into a tiered BudgetAnalysis.
    """
    t0 = time.monotonic()
    agent_name = "budget"

    llm = get_llm_for_agent(agent_name)
    tools = ToolRegistry.get_for_agent(agent_name)
    llm_with_tools = llm.bind_tools(tools)
    structured_llm = llm.with_structured_output(BudgetAnalysis, method="function_calling")

    system_prompt = get_prompt(agent_name)
    constraints = state.get("constraints", {})
    num_travelers = constraints.get("num_travelers", 1)
    num_days = constraints.get("duration_days") or _calc_days(
        constraints.get("departure_date"), constraints.get("return_date")
    )
    budget_usd = constraints.get("budget_usd")
    budget_tier = constraints.get("budget_tier", "mid")
    errors: list[dict] = []

    flight_summary = _summarize_flights(state.get("flight_results"))
    hotel_summary = _summarize_hotels(state.get("hotel_results"))
    exp_summary = _summarize_experiences(state.get("experience_results", []))

    # Optional: currency conversion if destination uses non-USD currency
    dest_info = state.get("destination_info") or {}
    local_currency = dest_info.get("currency", "USD")
    currency_context = ""
    if local_currency and local_currency != "USD":
        try:
            messages = [
                SystemMessage(content="You are a currency tool caller."),
                HumanMessage(
                    content=(
                        f"Convert 1 USD to {local_currency} "
                        "using the convert_currency tool."
                    )
                ),
            ]
            current_messages = list(messages)
            for _ in range(2):
                response = await llm_with_tools.ainvoke(current_messages)
                if not response.tool_calls:
                    break
                current_messages.append(response)
                for tc in response.tool_calls:
                    tool_fn = ToolRegistry.get(tc["name"])
                    result = await tool_fn.ainvoke(tc["args"])
                    currency_context = f"\nLocal currency conversion: {result}"
                    current_messages.append(
                        ToolMessage(content=str(result), tool_call_id=tc["id"])
                    )
                break
        except Exception as exc:
            errors.append(
                make_error_record(
                    source="budget_node",
                    code="CURRENCY_LOOKUP_FAILED",
                    message=f"Currency conversion lookup failed: {exc}",
                    recoverable=True,
                    details={"exception_type": type(exc).__name__},
                )
            )

    synthesis_messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Produce a BudgetAnalysis for this trip:\n\n"
                f"Travelers: {num_travelers}, Days: {num_days}\n"
                f"User budget: {'$' + str(budget_usd) if budget_usd else 'not specified'} "
                f"({budget_tier} tier)\n\n"
                f"Flight data:\n{flight_summary}\n\n"
                f"Hotel data:\n{hotel_summary}\n\n"
                f"Experiences data:\n{exp_summary}"
                f"{currency_context}"
            )
        ),
    ]

    try:
        budget = BudgetAnalysis.model_validate(
            await structured_llm.ainvoke(synthesis_messages)
        )
    except Exception as exc:
        errors.append(
            make_error_record(
                source="budget_node",
                code="BUDGET_SYNTHESIS_ERROR",
                message=f"Budget synthesis failed: {exc}",
                recoverable=True,
                details={"exception_type": type(exc).__name__},
            )
        )
        budget = _fallback_budget_analysis(
            num_days=num_days,
            num_travelers=num_travelers,
            requested_budget_usd=budget_usd,
            requested_budget_tier=budget_tier,
            flight_results=state.get("flight_results") or {},
            hotel_results=state.get("hotel_results") or {},
            experience_results=state.get("experience_results") or [],
        )

    duration_ms = round((time.monotonic() - t0) * 1000)
    timings = dict(state.get("agent_timings", {}))
    timings[agent_name] = duration_ms

    output = {
        "budget_analysis": budget.model_dump(),
        "agent_timings": timings,
    }
    if errors:
        output["errors"] = errors
    return output


def _calc_days(dep: str | None, ret: str | None) -> int:
    if not dep or not ret:
        return 3
    from datetime import date
    try:
        return max(1, (date.fromisoformat(ret) - date.fromisoformat(dep)).days)
    except Exception:
        return 3


def _summarize_flights(fr: dict | None) -> str:
    if not fr:
        return "No flight data available."
    opts = fr.get("options", [])
    if not opts:
        return "No flight options found."
    cheapest = fr.get("cheapest_usd", "?")
    fastest = fr.get("fastest_minutes", "?")
    return (
        f"{len(opts)} flight options found. "
        f"Cheapest: ${cheapest}. Fastest: {fastest} min. "
        f"Airlines: {', '.join(set(o.get('airline','') for o in opts[:3]))}"
    )


def _summarize_hotels(hr: dict | None) -> str:
    if not hr:
        return "No hotel data available."
    opts = hr.get("options", [])
    if not opts:
        return "No hotel options found."
    ppn_range = (
        f"${opts[0].get('price_per_night_usd', '?')} - "
        f"${opts[-1].get('price_per_night_usd', '?')}"
    )
    return (
        f"{len(opts)} hotel options. "
        f"Price per night: {ppn_range}. "
        f"Stars: {opts[0].get('star_rating', '?')}–{opts[-1].get('star_rating', '?')}"
    )


def _summarize_experiences(exps: list[dict]) -> str:
    if not exps:
        return "No experiences data available."
    cats = set(e.get("category", "") for e in exps)
    return f"{len(exps)} experiences across categories: {', '.join(cats)}"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if not isinstance(value, (int, float, str)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _fallback_budget_analysis(
    num_days: int,
    num_travelers: int,
    requested_budget_usd: float | None,
    requested_budget_tier: str,
    flight_results: dict,
    hotel_results: dict,
    experience_results: list[dict],
) -> BudgetAnalysis:
    days = max(1, int(num_days or 1))
    travelers = max(1, int(num_travelers or 1))

    flight_base = _safe_float(flight_results.get("cheapest_usd"), 0.0)
    if flight_base <= 0 and (flight_results.get("options") or []):
        flight_base = _safe_float(flight_results["options"][0].get("price_usd"), 0.0)
    flights_usd = round(flight_base * travelers, 2)

    hotel_ppn = _safe_float(hotel_results.get("cheapest_per_night_usd"), 0.0)
    if hotel_ppn <= 0 and (hotel_results.get("options") or []):
        hotel_ppn = _safe_float(
            hotel_results["options"][0].get("price_per_night_usd"),
            0.0,
        )
    if hotel_ppn <= 0:
        hotel_ppn = 120.0
    hotels_usd = round(hotel_ppn * days, 2)

    activities_count = len(experience_results)
    activity_unit = 25.0
    activities_usd = round(max(days * activity_unit, activities_count * 8.0), 2)

    food_usd = round(35.0 * days * travelers, 2)
    transport_usd = round(15.0 * days * travelers, 2)
    misc_usd = round(10.0 * days * travelers, 2)

    mid_total = round(
        flights_usd + hotels_usd + activities_usd + food_usd + transport_usd + misc_usd,
        2,
    )

    def build_tier(label: str, factor: float) -> BudgetTier:
        return BudgetTier(
            label=label,
            total_usd=round(mid_total * factor, 2),
            flights_usd=round(flights_usd * factor, 2),
            hotels_usd=round(hotels_usd * factor, 2),
            activities_usd=round(activities_usd * factor, 2),
            food_usd=round(food_usd * factor, 2),
            transport_usd=round(transport_usd * factor, 2),
            misc_usd=round(misc_usd * factor, 2),
        )

    budget_tier_obj = build_tier("budget", 0.8)
    mid_tier_obj = build_tier("mid", 1.0)
    luxury_tier_obj = build_tier("luxury", 1.6)

    valid_requested_tiers = {"budget", "mid", "luxury"}
    recommended = (
        requested_budget_tier
        if requested_budget_tier in valid_requested_tiers
        else "mid"
    )
    if requested_budget_usd:
        if requested_budget_usd < mid_tier_obj.total_usd * 0.9:
            recommended = "budget"
        elif requested_budget_usd > luxury_tier_obj.total_usd * 0.85:
            recommended = "luxury"
        else:
            recommended = "mid"

    line_items = [
        CostLineItem(
            category="flights",
            description="Round-trip flights",
            amount_usd=mid_tier_obj.flights_usd,
            per_person=False,
        ),
        CostLineItem(
            category="hotels",
            description="Accommodation",
            amount_usd=mid_tier_obj.hotels_usd,
            per_person=False,
        ),
        CostLineItem(
            category="activities",
            description="Tours and attractions",
            amount_usd=mid_tier_obj.activities_usd,
            per_person=False,
        ),
        CostLineItem(
            category="food",
            description="Meals",
            amount_usd=mid_tier_obj.food_usd,
            per_person=False,
        ),
        CostLineItem(
            category="transport",
            description="Local transport",
            amount_usd=mid_tier_obj.transport_usd,
            per_person=False,
        ),
        CostLineItem(
            category="misc",
            description="Buffer and incidental spend",
            amount_usd=mid_tier_obj.misc_usd,
            per_person=False,
        ),
    ]

    return BudgetAnalysis(
        num_days=days,
        num_travelers=travelers,
        currency="USD",
        budget=budget_tier_obj,
        mid=mid_tier_obj,
        luxury=luxury_tier_obj,
        recommended_tier=recommended,
        line_items=line_items,
        per_person_per_day_usd=round(mid_tier_obj.total_usd / (days * travelers), 2),
        savings_tips=[
            "Book flights 6-8 weeks early for better fares.",
            "Use public transport day passes where available.",
            "Keep one low-cost meal per day to reduce food spend.",
        ],
        cost_breakdown_note=(
            "Deterministic fallback estimate generated because budget synthesis failed."
        ),
    )
