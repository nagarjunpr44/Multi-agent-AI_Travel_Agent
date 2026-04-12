from __future__ import annotations

import json
import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agents.error_utils import make_error_record
from agents.llm_factory import get_llm_for_agent
from agents.state import TravelState
from prompts.loader import get_prompt
from schemas.hotel import HotelSearchParams, HotelSearchResult
from tools.registry import ToolRegistry


async def hotels_node(state: TravelState) -> dict:
    """Hotels Agent: searches for accommodations via Amadeus."""
    t0 = time.monotonic()
    agent_name = "hotels"

    constraints = state.get("constraints", {})
    destinations = constraints.get("destinations", [])
    city = destinations[0] if destinations else ""
    check_in = constraints.get("departure_date", "")
    check_out = constraints.get("return_date", "")
    num_travelers = constraints.get("num_travelers", 1)
    budget_usd = constraints.get("budget_usd")
    star_min = constraints.get("hotel_star_rating", 0) or 0
    errors: list[dict] = []

    llm = get_llm_for_agent(agent_name)
    tools = ToolRegistry.get_for_agent(agent_name)
    llm_with_tools = llm.bind_tools(tools)
    system_prompt = get_prompt(agent_name)

    hotel_result = _empty_hotel_result(
        city=city,
        check_in=check_in,
        check_out=check_out,
        num_travelers=num_travelers,
        source="not_available",
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Search for hotels:\n"
                f"City: {city}\n"
                f"Check-in: {check_in}, Check-out: {check_out}\n"
                f"Guests: {num_travelers}\n"
                f"Budget: {'$' + str(budget_usd) if budget_usd else 'flexible'}\n"
                f"Min stars: {star_min or 'no filter'}\n"
                f"Use the search_hotels tool. Infer IATA city code from city name."
            )
        ),
    ]

    try:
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
                current_messages.append(ToolMessage(content=raw_result, tool_call_id=tc["id"]))
            break

        if raw_result:
            try:
                hotel_data = json.loads(raw_result)
                hotel_result = HotelSearchResult.model_validate(hotel_data)
            except Exception as exc:
                errors.append(
                    make_error_record(
                        source="hotels_node",
                        code="HOTELS_PARSE_ERROR",
                        message="Failed to parse hotel tool output.",
                        recoverable=True,
                        details={"exception_type": type(exc).__name__},
                    )
                )
                hotel_result = _empty_hotel_result(
                    city=city,
                    check_in=check_in,
                    check_out=check_out,
                    num_travelers=num_travelers,
                    source="tool_output_parse_error",
                )
        else:
            errors.append(
                make_error_record(
                    source="hotels_node",
                    code="HOTELS_TOOL_NO_RESULT",
                    message="Hotel search completed without tool output.",
                    recoverable=True,
                )
            )
            hotel_result = _empty_hotel_result(
                city=city,
                check_in=check_in,
                check_out=check_out,
                num_travelers=num_travelers,
                source="tool_no_result",
            )
    except Exception as exc:
        errors.append(
            make_error_record(
                source="hotels_node",
                code="HOTELS_PROVIDER_ERROR",
                message=f"Hotel search failed: {exc}",
                recoverable=True,
                details={"exception_type": type(exc).__name__},
            )
        )
        hotel_result = _empty_hotel_result(
            city=city,
            check_in=check_in,
            check_out=check_out,
            num_travelers=num_travelers,
            source="provider_error",
        )

    duration_ms = round((time.monotonic() - t0) * 1000)
    timings = dict(state.get("agent_timings", {}))
    timings[agent_name] = duration_ms

    output = {
        "hotel_results": hotel_result.model_dump(),
        "agent_timings": timings,
    }
    if errors:
        output["errors"] = errors
    return output


def _safe_city_code(value: str, fallback: str) -> str:
    code = "".join(ch for ch in str(value).upper() if ch.isalpha())[:3]
    return code or fallback


def _empty_hotel_result(
    city: str,
    check_in: str,
    check_out: str,
    num_travelers: int,
    source: str,
) -> HotelSearchResult:
    params = HotelSearchParams(
        city_code=_safe_city_code(city, "NYC"),
        check_in=check_in or "2026-06-01",
        check_out=check_out or "2026-06-07",
        num_adults=max(1, int(num_travelers or 1)),
    )
    return HotelSearchResult(
        params=params,
        options=[],
        cheapest_per_night_usd=None,
        source=source,
        is_mock=False,
    )
