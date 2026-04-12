from __future__ import annotations

import json
import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agents.error_utils import make_error_record
from agents.llm_factory import get_llm_for_agent
from agents.state import TravelState
from prompts.loader import get_prompt
from schemas.flight import FlightSearchParams, FlightSearchResult
from tools.registry import ToolRegistry


async def flights_node(state: TravelState) -> dict:
    """
    Flights Agent: searches for flight options using the Amadeus tool.
    Returns a structured FlightSearchResult.
    """
    t0 = time.monotonic()
    agent_name = "flights"

    constraints = state.get("constraints", {})
    origin = constraints.get("origin_city", "")
    destinations = constraints.get("destinations", [])
    dest = destinations[0] if destinations else ""
    departure_date = constraints.get("departure_date", "")
    return_date = constraints.get("return_date", "")
    num_travelers = constraints.get("num_travelers", 1)
    errors: list[dict] = []

    llm = get_llm_for_agent(agent_name)
    tools = ToolRegistry.get_for_agent(agent_name)
    llm_with_tools = llm.bind_tools(tools)
    system_prompt = get_prompt(agent_name)

    flight_result = _empty_flight_result(
        origin=origin,
        destination=dest,
        departure_date=departure_date,
        return_date=return_date,
        num_travelers=num_travelers,
        source="not_available",
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Search for flights:\n"
                f"Origin: {origin}\n"
                f"Destination: {dest}\n"
                f"Departure: {departure_date}\n"
                f"Return: {return_date}\n"
                f"Travelers: {num_travelers}\n"
                f"User query: {state['user_query']}\n\n"
                f"Use the search_flights tool. Infer IATA codes from city names."
            )
        ),
    ]

    try:
        # Tool-calling loop
        raw_result: str = ""
        current_messages = list(messages)
        for _ in range(3):
            response = await llm_with_tools.ainvoke(current_messages)
            if not response.tool_calls:
                break

            current_messages.append(response)
            for tc in response.tool_calls:
                tool_fn = ToolRegistry.get(tc["name"])
                result = await tool_fn.ainvoke(tc["args"])
                raw_result = str(result)
                current_messages.append(
                    ToolMessage(content=raw_result, tool_call_id=tc["id"])
                )
            break  # Only need one flight search call

        if raw_result:
            try:
                flight_data = json.loads(raw_result)
                flight_result = FlightSearchResult.model_validate(flight_data)
            except Exception as exc:
                errors.append(
                    make_error_record(
                        source="flights_node",
                        code="FLIGHTS_PARSE_ERROR",
                        message="Failed to parse flight tool output.",
                        recoverable=True,
                        details={"exception_type": type(exc).__name__},
                    )
                )
                flight_result = _empty_flight_result(
                    origin=origin,
                    destination=dest,
                    departure_date=departure_date,
                    return_date=return_date,
                    num_travelers=num_travelers,
                    source="tool_output_parse_error",
                )
        else:
            errors.append(
                make_error_record(
                    source="flights_node",
                    code="FLIGHTS_TOOL_NO_RESULT",
                    message="Flight search completed without tool output.",
                    recoverable=True,
                )
            )
            flight_result = _empty_flight_result(
                origin=origin,
                destination=dest,
                departure_date=departure_date,
                return_date=return_date,
                num_travelers=num_travelers,
                source="tool_no_result",
            )

    except Exception as exc:
        errors.append(
            make_error_record(
                source="flights_node",
                code="FLIGHTS_PROVIDER_ERROR",
                message=f"Flight search failed: {exc}",
                recoverable=True,
                details={"exception_type": type(exc).__name__},
            )
        )
        flight_result = _empty_flight_result(
            origin=origin,
            destination=dest,
            departure_date=departure_date,
            return_date=return_date,
            num_travelers=num_travelers,
            source="provider_error",
        )

    duration_ms = round((time.monotonic() - t0) * 1000)
    timings = dict(state.get("agent_timings", {}))
    timings[agent_name] = duration_ms

    output = {
        "flight_results": flight_result.model_dump(),
        "agent_timings": timings,
    }
    if errors:
        output["errors"] = errors
    return output


def _safe_iata(value: str, fallback: str) -> str:
    code = "".join(ch for ch in str(value).upper() if ch.isalpha())[:3]
    return code or fallback


def _empty_flight_result(
    origin: str,
    destination: str,
    departure_date: str,
    return_date: str,
    num_travelers: int,
    source: str,
) -> FlightSearchResult:
    params = FlightSearchParams(
        origin=_safe_iata(origin, "AAA"),
        destination=_safe_iata(destination, "BBB"),
        departure_date=departure_date or "2026-06-01",
        return_date=return_date or None,
        num_adults=max(1, int(num_travelers or 1)),
    )
    return FlightSearchResult(
        params=params,
        options=[],
        cheapest_usd=None,
        fastest_minutes=None,
        source=source,
        is_mock=False,
    )
