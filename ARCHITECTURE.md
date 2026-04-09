# AgenticTripPlanner — Architecture Reference

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [System Overview](#2-system-overview)
3. [LangGraph Node Structure](#3-langgraph-node-structure)
4. [State Definition](#4-state-definition)
5. [Agent Specifications](#5-agent-specifications)
6. [Routing Logic](#6-routing-logic)
7. [Schemas](#7-schemas)
8. [Tools & External APIs](#8-tools--external-apis)
9. [Configuration](#9-configuration)
10. [Database & Persistence](#10-database--persistence)
11. [FastAPI Application](#11-fastapi-application)
12. [Streamlit UI](#12-streamlit-ui)
13. [Observability](#13-observability)
14. [Prompts](#14-prompts)
15. [Dependencies](#15-dependencies)
16. [Key Design Patterns](#16-key-design-patterns)

---

## 1. Project Structure

```
AgenticTripPlanner/
├── agents/                        # LangGraph multi-agent orchestration
│   ├── state.py                  # TravelState TypedDict with reducers
│   ├── graph.py                  # StateGraph builder & compilation
│   ├── router.py                 # Conditional edge routing functions
│   ├── llm_factory.py            # LLM instantiation & per-agent caching
│   ├── supervisor/agent.py       # Execution plan generation
│   ├── research/agent.py         # Destination research (web + weather + TripAdvisor)
│   ├── flights/agent.py          # Flight search via Amadeus
│   ├── hotels/agent.py           # Hotel search via Amadeus
│   ├── experiences/agent.py      # POI discovery via Foursquare
│   ├── budget/agent.py           # Cost synthesis into tiered analysis
│   ├── itinerary/agent.py        # Day-by-day plan generation with revision support
│   ├── validator/agent.py        # Quality critique & structured scoring
│   ├── booking/agent.py          # Booking package assembly (pre-booking)
│   └── memory/agent.py           # ChromaDB user context load/save
│
├── schemas/                       # Pydantic v2 data models
│   ├── agent_output.py           # SupervisorPlan, DestinationInfo, ValidationResult, BookingResult
│   ├── trip.py                   # TripRequest, TripResponse, TripConstraints, HITLResumeRequest
│   ├── itinerary.py              # Itinerary, DayPlan, Activity, Experience
│   ├── flight.py                 # FlightSearchParams, FlightOption, FlightSearchResult
│   ├── hotel.py                  # HotelSearchParams, HotelOption, HotelSearchResult
│   └── budget.py                 # BudgetAnalysis, BudgetTier, CostLineItem
│
├── tools/                         # LangChain tools wrapping external APIs
│   ├── registry.py               # ToolRegistry — agent-to-tool mapping, lazy init
│   ├── flights.py                # search_flights_tool (Amadeus)
│   ├── hotels.py                 # search_hotels_tool (Amadeus)
│   ├── places.py                 # search_places_tool (Foursquare)
│   ├── research.py               # web_research_tool (Tavily)
│   ├── weather.py                # get_weather_tool (OpenWeatherMap)
│   ├── maps.py                   # get_travel_distance_tool (Google Maps)
│   ├── currency.py               # convert_currency_tool (OpenExchangeRates)
│   ├── tripadvisor.py            # search_tripadvisor_tool (TripAdvisor Content API)
│   └── mcp_client.py            # Optional MCP (Model Context Protocol) integration
│
├── api/                           # FastAPI application layer
│   ├── app.py                    # App factory, CORS, lifespan (startup/shutdown)
│   ├── dependencies.py           # DBSession, Publisher (request-scoped DI)
│   ├── middleware.py             # RequestIDMiddleware
│   └── routes/
│       ├── planning.py           # POST /trips — kick off async graph execution
│       ├── trips.py              # GET /trips, GET /trips/{id}, DELETE /trips/{id}
│       ├── streaming.py          # GET /trips/{id}/stream — SSE event stream
│       ├── hitl.py               # POST /trips/{id}/approve|reject — HITL resume
│       ├── websocket.py          # WebSocket alternative
│       └── health.py             # GET /health
│
├── ui/                            # Streamlit frontend
│   ├── app.py                    # Page router + sidebar config
│   ├── pages/
│   │   ├── plan_trip.py          # Chat intake + live progress + results display
│   │   └── my_trips.py           # Historical trips viewer
│   └── components/hitl.py        # HITL approval UI
│
├── config/
│   ├── settings.py               # Pydantic Settings (all env vars, composed)
│   ├── model_config.py           # Per-agent LLM model/temperature overrides
│   └── __init__.py
│
├── db/
│   ├── connection.py             # SQLAlchemy async engine + session factory
│   ├── models.py                 # ORM: Trip model
│   └── repository.py             # TripRepository (CRUD)
│
├── cache/
│   └── redis_client.py          # Async Redis connection pool + stream pub/sub
│
├── memory/
│   ├── context_manager.py       # load_user_context / save_trip_summary (ChromaDB)
│   ├── embeddings.py            # Embedding provider setup
│   └── chroma_store.py          # ChromaDB collection management
│
├── observability/
│   ├── logging.py               # Structured logging (structlog)
│   ├── tracing.py               # OpenTelemetry + LangSmith
│   └── metrics.py               # Prometheus metrics
│
├── prompts/
│   ├── loader.py                # Dynamic prompt version loader
│   └── v1/all_prompts.py        # All agent system prompts
│
├── main.py                       # CLI entry (FastAPI | Streamlit | Alembic migrations)
├── test_agent.py                 # Standalone end-to-end agent test
├── pyproject.toml                # Project metadata + dependencies (uv)
├── docker-compose.yml            # PostgreSQL, Redis, ChromaDB services
├── Dockerfile                    # API container image
└── .env / .env.example           # Environment variables
```

---

## 2. System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Streamlit UI  :8501                     │
│   Chat intake (TravelBot) → POST /trips → SSE progress stream   │
│   Results render: itinerary + booking summary                   │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP / SSE
┌───────────────────────────▼─────────────────────────────────────┐
│                        FastAPI  :8000                           │
│   POST /trips  →  creates DB record  →  spawns background task  │
│   GET  /trips/{id}/stream  ←  Redis Stream (pub/sub)            │
│   POST /trips/{id}/approve  →  resumes graph from HITL pause    │
└───────────────────────────┬─────────────────────────────────────┘
                            │ astream_events
┌───────────────────────────▼─────────────────────────────────────┐
│                     LangGraph StateGraph                        │
│   Checkpointed on PostgreSQL (prod) / MemorySaver (dev)         │
│                                                                 │
│   memory_load → supervisor → [4× parallel] → budget            │
│   → itinerary → validator → {revision loop} → booking          │
│   → memory_save                                                 │
└───────────────────────────┬─────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────────┐
        ▼                   ▼                       ▼
   Amadeus API         Foursquare            OpenWeatherMap
   Flight+Hotel        Places v3             Forecast API
        │                   │                       │
   Tavily Search       Google Maps            OpenExchangeRates
   TripAdvisor         Distance Matrix        Currency API
        │                   │
   ChromaDB            PostgreSQL              Redis
   (user memory)       (trip store)            (event stream)
```

---

## 3. LangGraph Node Structure

### Graph Flow Diagram

```
START
  │
  ▼
┌─────────────┐
│ memory_load │  Load past user preferences from ChromaDB
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ supervisor_node │  Parse request → generate execution_plan + parallel_targets
└────────┬────────┘
         │
         │  route_after_supervisor()
         │  Returns: list[Send(target, state)]
         │
    ┌────┴─────────────────────────────────────┐
    │    Fan-out (concurrent via Send API)      │
    │                                           │
    ▼            ▼            ▼            ▼   │
┌────────┐ ┌────────┐ ┌────────────┐ ┌──────┐  │
│research│ │flights │ │  hotels   │ │ exps │  │
│ _node  │ │ _node  │ │   _node   │ │_node │  │
└────┬───┘ └───┬────┘ └─────┬──────┘ └──┬───┘  │
     │         │            │           │      │
     └─────────┴────────────┴───────────┘      │
                            │  (converge)       │
       All 4 write to state ▼                  │
                    ┌─────────────┐            │
                    │ budget_node │            │
                    └──────┬──────┘            │
                           │                  │
                           ▼                  │
                    ┌──────────────┐          │
                    │itinerary_node│◄─────────┘
                    └──────┬───────┘     (revision loop)
                           │
                           ▼
                    ┌───────────────┐
                    │validator_node │
                    └──────┬────────┘
                           │
                  route_after_validator()
                           │
                ┌──────────┴──────────┐
    score < 0.75 &                 score ≥ 0.75
    revision_count < 2             OR max revisions
                │                        │
                ▼                        ▼
    [REVISION LOOP]             ┌──────────────┐
    revision_count += 1         │ booking_node │
    revision_feedback ← issues  └──────┬───────┘
    → itinerary_node again             │
                                [HITL INTERRUPT]
                                if mode == "hitl"
                                pauses here for approval
                                       │
                                       ▼
                               ┌─────────────┐
                               │ memory_save │
                               └──────┬──────┘
                                      │
                                     END
```

### Node Summary Table

| Node | Type | Dependencies | Output Fields |
|------|------|-------------|---------------|
| `memory_load` | Sequential | session_id, user_query | user_context |
| `supervisor_node` | Sequential | user_query, constraints, user_context | execution_plan, parallel_targets, supervisor_plan |
| `research_node` | Parallel | destination, dates | destination_info |
| `flights_node` | Parallel | origin, dest, dates, num_travelers | flight_results |
| `hotels_node` | Parallel | city, dates, budget | hotel_results |
| `experiences_node` | Parallel | city, preferences | experience_results |
| `budget_node` | Sequential | flights, hotels, experiences, constraints | budget_analysis |
| `itinerary_node` | Sequential | all above + revision_feedback | itinerary |
| `validator_node` | Sequential | itinerary, budget, constraints | validation_result, revision_feedback |
| `booking_node` | Sequential | flights, hotels, budget, human_approved | booking_result, status |
| `memory_save` | Sequential | itinerary, booking | (persists to ChromaDB) |

### Retry Policy (Parallel Nodes)

Transient failures on `research_node`, `flights_node`, `hotels_node`, `experiences_node` use exponential backoff:
- Initial delay: 2s
- Max delay: 60s
- Max attempts: 3

### Checkpointing

| Environment | Checkpointer | Storage |
|------------|-------------|---------|
| Production | `AsyncPostgresSaver` | PostgreSQL (`checkpoint_db_url`) |
| Local / Dev | `MemorySaver` | In-process memory |

---

## 4. State Definition

**File:** `agents/state.py`

```python
class TravelState(TypedDict):
    # ── Session & Input ────────────────────────────────────────────
    session_id:         str
    user_query:         str
    constraints:        dict                    # serialized TripConstraints
    mode:               str                     # "autonomous" | "hitl"

    # ── Conversation ───────────────────────────────────────────────
    messages: Annotated[list[BaseMessage], add_messages]  # accumulated

    # ── Supervisor ─────────────────────────────────────────────────
    execution_plan:     list[str]
    parallel_targets:   list[str]
    supervisor_plan:    dict | None

    # ── Parallel Agent Outputs ─────────────────────────────────────
    destination_info:   dict | None             # DestinationInfo
    flight_results:     dict | None             # FlightSearchResult
    hotel_results:      dict | None             # HotelSearchResult
    experience_results: list[dict]              # list[Experience]

    # ── Sequential Agent Outputs ───────────────────────────────────
    budget_analysis:    dict | None             # BudgetAnalysis
    itinerary:          dict | None             # Itinerary
    validation_result:  dict | None             # ValidationResult
    booking_result:     dict | None             # BookingResult

    # ── User Context & HITL ────────────────────────────────────────
    user_context:       dict | None             # from ChromaDB
    human_feedback:     str | None
    human_approved:     bool | None

    # ── Revision Control ───────────────────────────────────────────
    revision_feedback:  str | None              # validator issues → itinerary
    revision_count:     int

    # ── Lifecycle ──────────────────────────────────────────────────
    status:             str                     # queued|running|paused_hitl|complete|failed
    errors: Annotated[list[dict], operator.add] # accumulated (never overwritten)

    # ── Observability ──────────────────────────────────────────────
    agent_timings: Annotated[dict[str, float], _merge_dicts]  # agent → ms
```

**Custom Reducers:**
- `add_messages` — append-only, deduplicates by message id
- `operator.add` — append-only for errors list
- `_merge_dicts` — merge-update for agent_timings (last write wins per key)

---

## 5. Agent Specifications

### Supervisor Agent
**File:** `agents/supervisor/agent.py`

| | |
|---|---|
| **Input** | user_query, constraints, user_context |
| **LLM mode** | Structured output (`SupervisorPlan`) via `function_calling` |
| **Decides** | Which agents to run in parallel, sequential order, constraints parsing |
| **Output** | execution_plan, parallel_targets, supervisor_plan |

---

### Research Agent
**File:** `agents/research/agent.py`

| | |
|---|---|
| **Input** | destination, departure_date, return_date |
| **Tools** | web_research_tool, get_weather_tool, search_tripadvisor_tool + optional MCP tools |
| **LLM mode** | `create_react_agent` (multi-turn ReAct) → structured `DestinationInfo` synthesis |
| **Output** | destination_info (highlights, local_tips, best_season, visa, currency, timezone) |

---

### Flights Agent
**File:** `agents/flights/agent.py`

| | |
|---|---|
| **Input** | origin_city, destinations, departure_date, return_date, num_travelers |
| **Tool** | search_flights_tool (Amadeus Flight Offers Search API) |
| **Failure behavior** | Returns provider errors if credentials are missing or API call fails |
| **Output** | flight_results (options with price, duration, airline, refundability, offer IDs) |

---

### Hotels Agent
**File:** `agents/hotels/agent.py`

| | |
|---|---|
| **Input** | destination city, check_in, check_out, num_adults, budget, star_rating |
| **Tool** | search_hotels_tool (Amadeus Hotel Search — 2 steps: location lookup → offers) |
| **Failure behavior** | Returns provider errors if credentials are missing or API call fails |
| **Output** | hotel_results (options with price/night, amenities, stars, offer IDs) |

---

### Experiences Agent
**File:** `agents/experiences/agent.py`

| | |
|---|---|
| **Input** | destination city, activity_preferences, dietary_restrictions |
| **Tool** | search_places_tool (Foursquare Places API v3) |
| **Categories** | restaurant, attraction, hidden_gem, activity (4 parallel searches) |
| **Failure behavior** | Empty result list when no tool data is returned |
| **Output** | experience_results (name, address, rating, category, description, lat/lng) |

---

### Budget Agent
**File:** `agents/budget/agent.py`

| | |
|---|---|
| **Input** | flight_results, hotel_results, experience_results, duration_days, num_travelers |
| **Tool** | convert_currency_tool (optional, for local currency context) |
| **LLM mode** | Structured output (`BudgetAnalysis`) via `function_calling` |
| **Day default** | 3 days (if dates missing); prefers `constraints.duration_days` |
| **Output** | budget_analysis (budget/mid/luxury tiers, per-category breakdowns, savings_tips) |

---

### Itinerary Agent
**File:** `agents/itinerary/agent.py`

| | |
|---|---|
| **Input** | All above outputs + constraints, optional revision_feedback |
| **Tool** | get_travel_distance_tool (Google Maps — sample routing between top activities) |
| **LLM mode** | Structured output (`Itinerary`) |
| **Context fed to LLM** | Full experience details (address, rating, category, description), flight arrival/departure times, hotel address, per-category budget breakdown |
| **Day default** | Checks `constraints.duration_days` → date arithmetic → falls back to 3 |
| **Revision** | Injects revision_feedback as additional instruction when revision_count > 0 |
| **Output** | itinerary (days with morning/afternoon/evening activities, costs, tips) |

**Context Block Fed to LLM (per experience):**
```
- Musée du Louvre | 75001 Paris | Rating: 4.7 | [attraction]
  World's largest art museum with iconic collections...
```

---

### Validator Agent
**File:** `agents/validator/agent.py`

| | |
|---|---|
| **Input** | itinerary, budget_analysis, all search results, constraints |
| **LLM mode** | Structured output (`ValidationResult`) |
| **Scores** | feasibility, budget_alignment, coverage, quality (each 0–1, averaged) |
| **Pass threshold** | 0.75 (configurable via `settings.app.validator_pass_threshold`) |
| **On failure** | Builds detailed `revision_feedback` from issues[] + suggestions[], increments revision_count |
| **Max revisions** | 2 (configurable via `settings.app.max_revision_cycles`) |
| **Output** | validation_result, revision_feedback, revision_count |

**Routing decision:**
```
score < 0.75 AND revision_count < 2  →  itinerary_node (targeted revision)
score >= 0.75 OR revision_count == 2  →  booking_node
```

---

### Booking Agent
**File:** `agents/booking/agent.py`

| | |
|---|---|
| **Input** | flight_results, hotel_results, budget_analysis, constraints, session_id, human_feedback |
| **HITL Guard** | If mode=="hitl" and human_approved is None → return status="awaiting_approval" |
| **Step 1** | `_build_booking_package()` — extract real Amadeus offer IDs, calculate true total (no LLM) |
| **Step 2** | `_generate_summary()` — LLM writes 2–3 sentence human-readable summary |
| **Status** | `ready_to_book` (pre-booking plan; live booking via Duffel/LiteAPI is future work) |
| **Output** | booking_result (reference, flight/hotel bookings, price_breakdown, booking_instructions, summary) |

**Price breakdown fields:**
```
flights_usd, hotel_usd, activities_usd, food_usd, transport_usd, misc_usd, total_usd
```

---

### Memory Agents
**File:** `agents/memory/agent.py`

| Node | Action |
|------|--------|
| `memory_load` | Query ChromaDB with user_query → retrieve past trips & preferences → user_context |
| `memory_save` | Build trip summary, embed into ChromaDB with session_id + user_id metadata |

---

## 6. Routing Logic

**File:** `agents/router.py`

### `route_after_supervisor(state) -> list[Send]`

```python
# Reads: state["parallel_targets"] (set by supervisor)
# Falls back to all 4 if missing
targets = state.get("parallel_targets") or ["research", "flights", "hotels", "experiences"]
return [Send(f"{t}_node", state) for t in targets]
```

### `route_after_validator(state) -> str`

```python
result = state.get("validation_result") or {}
score = result.get("score", 1.0)
revision_count = state.get("revision_count", 0)
MAX = settings.app.max_revision_cycles  # default: 2

if score < settings.app.validator_pass_threshold and revision_count < MAX:
    return "itinerary_node"   # targeted revision
return "booking_node"         # proceed to booking
```

---

## 7. Schemas

### TripConstraints (`schemas/trip.py`)

| Field | Type | Description |
|-------|------|-------------|
| budget_usd | float \| None | Total budget in USD |
| budget_tier | str | "budget" \| "mid" \| "luxury" |
| departure_date | str \| None | YYYY-MM-DD |
| return_date | str \| None | YYYY-MM-DD |
| duration_days | int \| None | Explicit trip length (overrides date calc) |
| num_travelers | int | Default 1 |
| origin_city | str \| None | IATA-resolvable departure city |
| destinations | list[str] | Target cities/countries |
| preferred_airlines | list[str] | Optional airline preferences |
| hotel_star_rating | int \| None | Minimum star filter |
| dietary_restrictions | list[str] | e.g. ["vegetarian", "gluten-free"] |
| activity_preferences | list[str] | e.g. ["museums", "hiking", "wine"] |
| accessibility_needs | str \| None | Accessibility requirements |

### BookingResult (`schemas/agent_output.py`)

| Field | Type | Description |
|-------|------|-------------|
| booking_reference | str | e.g. "TRIP-{session_id[:8]}" |
| status | str | "ready_to_book" \| "awaiting_approval" \| "skipped" |
| flight_offer_id | str \| None | Amadeus flight offer ID |
| hotel_offer_id | str \| None | Amadeus hotel offer ID |
| flight_booking | dict \| None | Airline, price, route summary |
| hotel_booking | dict \| None | Hotel name, price/night, stars |
| total_estimated_usd | float \| None | Full trip cost estimate |
| price_breakdown | dict \| None | Per-category cost dict |
| booking_instructions | list[str] \| None | Step-by-step next actions |
| summary | str \| None | LLM-generated trip summary |
| is_real_booking | bool | False (pre-booking plan) |

### ValidationResult (`schemas/agent_output.py`)

| Field | Type | Description |
|-------|------|-------------|
| score | float | Composite 0–1 score |
| passed | bool | score >= threshold |
| issues | list[str] | Specific problems found |
| suggestions | list[str] | Improvement ideas |
| feasibility_score | float | Can it be done physically? |
| budget_alignment_score | float | Costs within constraints? |
| coverage_score | float | Activities cover interests? |
| quality_score | float | Writing quality, specificity? |

### BudgetAnalysis (`schemas/budget.py`)

```
BudgetAnalysis
├── num_days, num_travelers, currency
├── budget: BudgetTier    (low-cost options)
├── mid: BudgetTier       (recommended)
├── luxury: BudgetTier    (premium options)
├── recommended_tier: str
├── line_items: list[CostLineItem]
├── per_person_per_day_usd: float
└── savings_tips: list[str]

BudgetTier
└── label, total_usd, flights_usd, hotels_usd,
    activities_usd, food_usd, transport_usd, misc_usd
```

### Itinerary (`schemas/itinerary.py`)

```
Itinerary
└── title, destination, num_days, num_travelers
    days: list[DayPlan]
    total_activities_cost_usd, highlights[], travel_tips[], best_neighborhoods[]

DayPlan
└── day_number, date, city, theme
    morning: list[Activity]    # 08:00–12:00
    afternoon: list[Activity]  # 12:00–18:00
    evening: list[Activity]    # 18:00–22:00
    travel_between_venues_minutes, day_total_cost_usd, notes

Activity
└── name, description, location, duration_minutes, cost_usd,
    category (sightseeing|food|adventure|culture|transport),
    booking_required, booking_url, lat, lng
```

---

## 8. Tools & External APIs

### Tool Registry (`tools/registry.py`)

**Agent → Tools mapping:**

| Agent | Tools |
|-------|-------|
| supervisor | _(none)_ |
| research | web_research_tool, get_weather_tool, search_tripadvisor_tool |
| flights | search_flights_tool |
| hotels | search_hotels_tool |
| experiences | search_places_tool |
| budget | convert_currency_tool |
| itinerary | get_travel_distance_tool |
| validator | _(none)_ |
| booking | search_flights_tool, search_hotels_tool |

### External API Reference

| Tool | Provider | API | Env Key |
|------|----------|-----|---------|
| search_flights_tool | Amadeus | Flight Offers Search v2 | AMADEUS_API_KEY + SECRET |
| search_hotels_tool | Amadeus | Hotel Search v3 (2-step) | AMADEUS_API_KEY + SECRET |
| search_places_tool | Foursquare | Places API v3 | FOURSQUARE_API_KEY |
| web_research_tool | Tavily | Search + langchain-tavily | TAVILY_API_KEY |
| get_weather_tool | OpenWeatherMap | Current + Forecast | OPENWEATHERMAP_API_KEY |
| get_travel_distance_tool | Google Maps | Distance Matrix | GOOGLE_MAPS_API_KEY |
| convert_currency_tool | OpenExchangeRates | Latest rates | EXCHANGE_RATES_API_KEY |
| search_tripadvisor_tool | TripAdvisor | Content API v1 | TRIPADVISOR_API_KEY |

---

## 9. Configuration

**File:** `config/settings.py` — Composed Pydantic `BaseSettings`

```python
settings.llm          # LLMSettings
settings.db           # DatabaseSettings
settings.redis        # RedisSettings
settings.chroma       # ChromaSettings
settings.api_keys     # APIKeySettings
settings.app          # AppSettings
```

### Key AppSettings

| Setting | Default | Description |
|---------|---------|-------------|
| mcp_enabled | false | Enable MCP tool integration |
| max_revision_cycles | 2 | Max itinerary revision loops |
| validator_pass_threshold | 0.75 | Min score to pass validation |
| max_graph_steps | 50 | LangGraph step limit |
| tool_max_retries | 3 | Tool call retry count |
| tool_timeout_seconds | 30 | Per-tool HTTP timeout |

### LLM Model Routing

Per-agent model selection via `config/model_config.py`:
- Supervisor: uses `supervisor_model` (configurable, default GPT-4o)
- All other agents: uses `fast_model` (default GPT-4o-mini)
- Validator: optionally overridden with higher-capability model
- Structured outputs use `method="function_calling"` on all agents

---

## 10. Database & Persistence

### PostgreSQL — Trip Storage

**ORM Model (`db/models.py`):**

| Column | Type | Description |
|--------|------|-------------|
| session_id | UUID (PK) | Trip identifier |
| user_query | TEXT | Original user request |
| constraints | JSONB | Serialized TripConstraints |
| itinerary | JSONB | Final Itinerary |
| booking | JSONB | Final BookingResult |
| raw_state | JSONB | Full TravelState snapshot |
| status | VARCHAR | queued\|running\|paused_hitl\|complete\|failed |
| created_at | TIMESTAMP | |
| updated_at | TIMESTAMP | |

**Repository (`db/repository.py`):**
```
create_trip, get_trip, list_trips, update_raw_state,
update_status, delete_trip, update_trip_status,
update_itinerary, update_booking
```

### LangGraph Checkpointer

- **Production:** `AsyncPostgresSaver` on `checkpoint_db_url`
- **Dev:** `MemorySaver` (in-process)
- Enables: graph resumption after HITL pause, crash recovery

### Redis — Event Streaming

- **Stream per trip:** `trip:events:{session_id}`
- **Events published:** `agent_start`, `agent_complete`, `graph_complete`, `error`
- **TTL:** `redis_stream_ttl_seconds` (default 3600s)
- **Consumed by:** SSE endpoint (`GET /trips/{id}/stream`)

### ChromaDB — User Memory

- **Collection:** `trip_memory`
- **Operation:** Embed trip summaries; retrieve top-N similar past trips by user_query
- **Metadata filters:** user_id, session_id, timestamp

---

## 11. FastAPI Application

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | /health | Readiness check |
| POST | /trips | Start async trip planning (202) |
| GET | /trips | List all trips (paginated) |
| GET | /trips/{id} | Fetch full trip (with raw_state) |
| DELETE | /trips/{id} | Delete trip record |
| GET | /trips/{id}/stream | SSE event stream |
| POST | /trips/{id}/approve | HITL resume with approval |
| POST | /trips/{id}/reject | HITL reject |
| WS | /ws/{id} | WebSocket events (alternative) |

### Startup Sequence (Lifespan)

```
1. Create DB tables (SQLAlchemy)
2. Connect Redis pool
3. Initialize ToolRegistry (lazy-load all tool callables)
4. Warm up LangGraph (compile StateGraph, connect checkpointer)
5. → Ready to serve
```

### Background Graph Execution

```python
# POST /trips triggers:
asyncio.create_task(_run_graph(session_id, request, publisher))

# _run_graph():
# 1. Save initial DB record (status=queued)
# 2. Compile graph with checkpointer
# 3. astream_events(input, config, version="v2")
# 4. On each event: publish to Redis stream
# 5. On completion: update DB (status=complete, save itinerary + booking)
# 6. On error: update DB (status=failed), publish error event
```

---

## 12. Streamlit UI

**File:** `ui/pages/plan_trip.py`

### Chat Intake Phase (TravelBot)

```
1. User sends message to TravelBot (powered by openai.chat.completions, streaming)
2. System prompt instructs TravelBot to collect:
   - Destination, dates, budget, travelers, interests
3. After at most 3 turns, TravelBot appends hidden JSON block:
   <!--PLAN_JSON { "destination": ..., "budget_usd": ..., ... } PLAN_JSON-->
4. UI strips this from visible output using regex
5. If no JSON found after 3 turns → force-extract via follow-up LLM call
```

### Planning Phase

```
1. Parse JSON → TripConstraints
2. POST /trips → get session_id
3. Open SSE stream (GET /trips/{id}/stream via sseclient)
4. For each SSE event:
   - Show "⏳ Running: {agent_name}" → "✓ {agent_name} done"
5. On graph_complete → fetch results (GET /trips/{id})
```

### Results Display

```
Results rendered as Markdown:
├── Daily Itinerary:
│   For each DayPlan:
│   ├── Day N — Date — City (theme)
│   ├── Morning: Activity list
│   ├── Afternoon: Activity list
│   └── Evening: Activity list + travel tip
│
└── Booking Summary:
    ├── Reference + Status
    ├── LLM summary paragraph
    ├── Total Estimated Cost + per-category breakdown
    ├── Flight details (airline, price)
    ├── Hotel details (name, price/night)
    ├── Next Steps (booking_instructions)
    └── "*Pre-booking plan*" disclaimer
```

---

## 13. Observability

| Layer | Tool | Output |
|-------|------|--------|
| Logging | structlog | Structured JSON logs, per-agent context |
| Tracing | LangSmith + OpenTelemetry | LangGraph run traces, per-node spans |
| Metrics | Prometheus | `/metrics` endpoint — agent timing histograms, error counters |
| Per-agent timing | `agent_timings` state field | Stored in trip raw_state, visible via GET /trips/{id} |

**LangSmith Configuration:**
```
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=AgenticTripPlanner
LANGSMITH_TRACING=true
```

---

## 14. Prompts

**File:** `prompts/v1/all_prompts.py`

| Prompt | Key Instructions |
|--------|-----------------|
| SUPERVISOR | Parse constraints from natural language, decide all 4 parallel targets, output valid `SupervisorPlan` |
| RESEARCH | Use web + weather + TripAdvisor tools, synthesize into `DestinationInfo`, cover visa/safety/culture/currency |
| FLIGHTS | Extract IATA codes, call Amadeus, flag cheapest + fastest options, note refundability |
| HOTELS | Extract city IATA, apply budget filter, call Amadeus 2-step search, note amenities + value |
| EXPERIENCES | Search Foursquare for 4 categories (restaurant, attraction, hidden_gem, activity), min 3–5 per cat |
| BUDGET | Synthesize into 3 tiers with per-category breakdown, provide concrete savings tips |
| ITINERARY | Day-by-day plan with morning/afternoon/evening slots, use real place names + addresses, account for travel time |
| VALIDATOR | Score 4 dimensions 0–1, list specific issues and suggestions, pass ≥ 0.75 |
| BOOKING | Extract Amadeus offer IDs, calculate true total, produce actionable booking instructions in numbered steps |
| MEMORY | Load past preferences to personalize; save trip summary with metadata for future retrieval |

---

## 15. Dependencies

**Package Manager:** `uv` (pyproject.toml)

| Category | Key Packages |
|----------|-------------|
| LangGraph | `langgraph`, `langgraph-checkpoint-postgres` |
| LLM | `langchain-openai`, `langchain-anthropic`, `langchain-core`, `langsmith` |
| Tools | `langchain-tavily`, `langchain-mcp-adapters`, `amadeus`, `httpx` |
| FastAPI | `fastapi`, `uvicorn[standard]`, `sse-starlette`, `sseclient-py`, `websockets` |
| Data | `pydantic>=2.10`, `pydantic-settings>=2.6`, `orjson` |
| Database | `sqlalchemy[asyncio]`, `asyncpg`, `aiosqlite`, `psycopg[binary]`, `alembic` |
| Cache | `redis>=7.0` |
| Vector Memory | `chromadb>=0.6` |
| Observability | `structlog`, `prometheus-client`, `opentelemetry-sdk` |
| UI | `streamlit`, `openai`, `plotly`, `folium` |
| Utils | `tenacity`, `python-dotenv`, `geopy`, `babel` |

---

## 16. Key Design Patterns

| Pattern | Where | Purpose |
|---------|-------|---------|
| **Fan-out via Send API** | `router.route_after_supervisor` | True parallel execution of 4 independent agents |
| **Accumulating reducers** | `TravelState.messages`, `.errors`, `.agent_timings` | State fields grow monotonically; never overwritten |
| **Structured LLM output** | All agents | `llm.with_structured_output(Schema, method="function_calling")` for type-safe outputs |
| **ReAct tool loop** | Research, Experiences | `create_react_agent` for multi-turn tool calling with observe/act cycles |
| **Revision loop** | Validator → Itinerary | Score-gated re-planning without re-running expensive parallel agents |
| **Two-step booking node** | Booking Agent | Pure data extraction (no LLM) → LLM summary only (grounded in real data) |
| **Pub/Sub streaming** | Redis + SSE | Decoupled real-time event delivery without long-polling |
| **HITL Interrupt** | LangGraph `interrupt()` | Graph pauses before booking; resumes after human approval via POST /approve |
| **Checkpointed execution** | AsyncPostgresSaver | Full graph state persisted; resumable after crash or HITL pause |
| **Tool Registry** | `tools/registry.py` | Centralized agent→tool mapping; tools initialized once at startup |
