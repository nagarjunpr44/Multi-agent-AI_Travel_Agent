from __future__ import annotations

import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from agents.error_utils import make_error_record
from agents.llm_factory import get_llm_for_agent
from agents.state import TravelState
from prompts.loader import get_prompt
from schemas.agent_output import DestinationInfo
from tools.mcp_client import get_mcp_tools
from tools.registry import ToolRegistry


async def research_node(state: TravelState) -> dict:
    """
    Research Agent: gathers destination intelligence using web search and weather tools.

    Uses create_react_agent to handle the tool-calling loop automatically, then
    does a separate structured-output synthesis pass over the collected tool results.
    """
    t0 = time.monotonic()
    agent_name = "research"

    llm = get_llm_for_agent(agent_name)
    tools = ToolRegistry.get_for_agent(agent_name)
    mcp_tools = await get_mcp_tools()
    if mcp_tools:
        tools = tools + mcp_tools
    system_prompt = get_prompt(agent_name)

    constraints = state.get("constraints", {})
    destinations = constraints.get("destinations", [])
    dest_str = ", ".join(destinations) if destinations else "the destination"
    departure_date = constraints.get("departure_date", "")
    return_date = constraints.get("return_date", "")
    errors: list[dict] = []

    destination_info = _fallback_destination_info(destinations)
    tool_results: list[str] = []

    # Step 1: ReAct agent handles tool-calling loop automatically
    try:
        react_agent = create_react_agent(llm, tools, prompt=system_prompt)
        agent_result = await react_agent.ainvoke({
            "messages": [
                HumanMessage(
                    content=(
                        f"Research destination: {dest_str}\n"
                        f"Travel dates: {departure_date} to {return_date}\n"
                        f"User query: {state['user_query']}\n\n"
                        f"Use ALL available tools:\n"
                        f"- web_research_tool: get destination intel, travel tips, local insights\n"
                        f"- get_weather_tool: weather forecast for the travel dates\n"
                        f"- search_tripadvisor_tool: destination ratings, top attractions, "
                        f"traveler reviews (call with category='geos' for overview, "
                        f"then category='attractions' for top sights)"
                    )
                )
            ]
        })

        # Extract all tool results from the ReAct conversation
        tool_results = [
            str(m.content)
            for m in agent_result.get("messages", [])
            if isinstance(m, ToolMessage)
        ]
    except Exception as exc:
        errors.append(
            make_error_record(
                source="research_node",
                code="RESEARCH_PROVIDER_ERROR",
                message=f"Research tool calls failed: {exc}",
                recoverable=True,
                details={"exception_type": type(exc).__name__},
            )
        )

    if tool_results:
        try:
            # Step 2: Synthesize tool results into a structured DestinationInfo
            structured_llm = llm.with_structured_output(DestinationInfo, method="function_calling")
            synthesis_messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"Based on this research data (web search, weather, TripAdvisor), "
                        f"produce the DestinationInfo for {dest_str}.\n\n"
                        "Research data:\n" + "\n\n".join(tool_results[-6:])
                    )
                ),
            ]
            destination_info = await structured_llm.ainvoke(synthesis_messages)
        except Exception as exc:
            errors.append(
                make_error_record(
                    source="research_node",
                    code="RESEARCH_SYNTHESIS_ERROR",
                    message=f"Destination synthesis failed: {exc}",
                    recoverable=True,
                    details={"exception_type": type(exc).__name__},
                )
            )
    else:
        errors.append(
            make_error_record(
                source="research_node",
                code="RESEARCH_NO_RESULTS",
                message="No research tool data was returned.",
                recoverable=True,
            )
        )

    duration_ms = round((time.monotonic() - t0) * 1000)
    timings = dict(state.get("agent_timings", {}))
    timings[agent_name] = duration_ms

    output = {
        "destination_info": destination_info.model_dump(),
        "agent_timings": timings,
    }
    if errors:
        output["errors"] = errors
    return output


def _fallback_destination_info(destinations: list[str]) -> DestinationInfo:
    destination = destinations[0] if destinations else "Unknown destination"
    return DestinationInfo(
        destination=destination,
        city=destination,
    )
