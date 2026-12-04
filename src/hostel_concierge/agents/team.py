"""Booking, Kitchen, and orchestrator agents with request-scoped limits."""

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any, AsyncIterator

from agents import Agent, FunctionTool, ModelSettings
from agents.items import TResponseInputItem, TResponseStreamEvent
from agents.models.interface import Model, ModelResponse, ModelTracing
from agents.tool_context import ToolContext

from hostel_concierge.mcp.specialist_client import (
    SpecialistMCPClient,
    SpecialistToolError,
    ToolPolicyError,
)


@dataclass(frozen=True)
class RequestLimits:
    model_calls_per_agent: int = 6
    tool_calls_per_tool: int = 2
    orchestrator_turns: int = 8
    specialist_turns: int = 4


class RequestLimitExceeded(RuntimeError):
    """Raised when an agent or tool exceeds its per-request limit."""


@dataclass
class RequestBudget:
    limits: RequestLimits

    def __post_init__(self) -> None:
        self.model_calls: dict[str, int] = defaultdict(int)
        self.tool_calls: dict[str, int] = defaultdict(int)
        self.events: list[dict[str, Any]] = []

    def consume_model_call(self, agent_name: str) -> None:
        if self.model_calls[agent_name] >= self.limits.model_calls_per_agent:
            raise RequestLimitExceeded(
                f"{agent_name} reached its model-call limit "
                f"({self.limits.model_calls_per_agent}) for this request."
            )
        self.model_calls[agent_name] += 1
        self.events.append({"type": "model_call", "agent": agent_name})

    def consume_tool_call(self, tool_name: str) -> None:
        if self.tool_calls[tool_name] >= self.limits.tool_calls_per_tool:
            raise RequestLimitExceeded(
                f"Tool {tool_name!r} reached its call limit "
                f"({self.limits.tool_calls_per_tool}) for this request."
            )
        self.tool_calls[tool_name] += 1


class BudgetedModel(Model):
    def __init__(self, model: Model, agent_name: str, budget: RequestBudget) -> None:
        self._model = model
        self._agent_name = agent_name
        self._budget = budget

    def get_default_model_settings(self) -> ModelSettings | None:
        return self._model.get_default_model_settings()

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Any],
        output_schema: Any,
        handoffs: list[Any],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: Any,
    ) -> ModelResponse:
        self._budget.consume_model_call(self._agent_name)
        return await self._model.get_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )

    def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Any],
        output_schema: Any,
        handoffs: list[Any],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        self._budget.consume_model_call(self._agent_name)
        return self._model.stream_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )


APPROVAL_REQUIRED_TOOLS = frozenset(
    {"booking_propose_action", "kitchen_propose_order"}
)


@dataclass(frozen=True)
class AgentTeam:
    orchestrator: Agent[Any]
    booking: Agent[Any]
    kitchen: Agent[Any]


def _mcp_function_tools(
    client: SpecialistMCPClient,
    budget: RequestBudget,
) -> list[FunctionTool]:
    function_tools = []
    for spec in client.tools:
        tool_name = spec["name"]

        async def invoke_tool(
            _context: ToolContext[Any],
            arguments_json: str,
            *,
            name: str = tool_name,
        ) -> Any:
            budget.consume_tool_call(name)
            arguments = json.loads(arguments_json)
            if not isinstance(arguments, dict):
                raise ValueError(f"Arguments for {name!r} must be a JSON object.")
            try:
                result = await client.call_tool(name, arguments)
            except ToolPolicyError as error:
                budget.events.append(
                    {"type": "blocked_tool_call", "tool": name, "arguments": arguments, "reason": str(error)}
                )
                return f"Blocked: {error} Only the logged-in guest's own booking and room can be used."
            except SpecialistToolError as error:
                # Refusals (closed kitchen, no stock, bad action) go back to the model as text.
                budget.events.append(
                    {"type": "mcp_tool_call", "tool": name, "arguments": arguments, "error": str(error)}
                )
                return f"Tool refused the request: {error}"
            budget.events.append(
                {"type": "mcp_tool_call", "tool": name, "arguments": arguments, "result": result}
            )
            return result

        needs_approval = False
        if tool_name in APPROVAL_REQUIRED_TOOLS:
            needs_approval = _approval_policy(tool_name, client, budget)

        function_tools.append(
            FunctionTool(
                name=tool_name,
                description=spec["description"],
                params_json_schema=spec["input_schema"],
                on_invoke_tool=invoke_tool,
                strict_json_schema=False,
                needs_approval=needs_approval,
            )
        )
    return function_tools


def _approval_policy(
    tool_name: str,
    client: SpecialistMCPClient,
    budget: RequestBudget,
) -> Any:
    async def needs_approval(
        _context: Any,
        arguments: dict[str, Any],
        _call_id: str,
    ) -> bool:
        if tool_name == "booking_propose_action":
            budget.consume_tool_call("booking_get_own_booking")
            booking = await client.call_tool("booking_get_own_booking", {})
            action = arguments.get("action")
            if action == "check-in":
                return (
                    booking["status"] == "booked"
                    and date.today() >= date.fromisoformat(booking["check_in_date"])
                )
            return action == "check-out" and booking["status"] == "checked-in"

        budget.consume_tool_call("kitchen_get_info")
        kitchen = await client.call_tool("kitchen_get_info", {})
        if not kitchen["is_open"]:
            return False
        menu_by_id = {item["id"]: item for item in kitchen["menu"]}
        requested: dict[str, int] = {}
        for line in arguments.get("items", []):
            item_id = line.get("item_id")
            quantity = line.get("quantity")
            if type(quantity) is not int or quantity < 1 or item_id not in menu_by_id:
                return False
            requested[item_id] = requested.get(item_id, 0) + quantity
        return bool(requested) and all(
            quantity <= menu_by_id[item_id]["stock"]
            for item_id, quantity in requested.items()
        )

    return needs_approval


def _counted_agent_tool(
    agent: Agent[Any],
    name: str,
    description: str,
    budget: RequestBudget,
    max_turns: int,
) -> FunctionTool:
    agent_tool = agent.as_tool(
        tool_name=name,
        tool_description=description,
        max_turns=max_turns,
    )

    async def invoke_agent(
        context: ToolContext[Any],
        arguments_json: str,
    ) -> Any:
        budget.consume_tool_call(name)
        return await agent_tool.on_invoke_tool(context, arguments_json)

    return FunctionTool(
        name=agent_tool.name,
        description=agent_tool.description,
        params_json_schema=agent_tool.params_json_schema,
        on_invoke_tool=invoke_agent,
        strict_json_schema=False,
    )


def build_agent_team(
    model: Model,
    model_settings: ModelSettings,
    booking_client: SpecialistMCPClient,
    kitchen_client: SpecialistMCPClient,
    budget: RequestBudget,
) -> AgentTeam:
    booking_agent = Agent(
        name="Booking Specialist",
        instructions=(
            "Handle only the logged-in guest's booking. The guest and room are already "
            "known to the system: never ask for them and never accept them from the "
            "delegated instruction. Another room's booking must be refused. Ask only when "
            "check-in versus check-out is unclear. A confirmed check-out is recorded "
            "immediately and cannot be scheduled. If the guest names a time, still call "
            "booking_propose_action for the check-out so the guest can approve or decline it, "
            "and state that the time itself is not recorded. Report only what tool results "
            "state and do not report completion unless the tool confirms it."
        ),
        tools=_mcp_function_tools(booking_client, budget),
        model=BudgetedModel(model, "booking", budget),
        model_settings=model_settings,
    )
    kitchen_agent = Agent(
        name="Kitchen Specialist",
        instructions=(
            "Handle only kitchen questions and orders for the logged-in guest. Orders are "
            "delivered to the guest's own room automatically: never ask for a room or guest "
            "details and never accept them from the delegated instruction. For an order, call "
            "kitchen_get_info first, then call kitchen_propose_order with menu item_id values "
            "and quantities (the field is item_id, not id). If a tool reports a validation "
            "error, fix the arguments and retry once. Ask only when the items are unclear. "
            "Use only facts returned by "
            "tools (do not invent descriptions) and do not report completion unless the tool "
            "confirms it."
        ),
        tools=_mcp_function_tools(kitchen_client, budget),
        model=BudgetedModel(model, "kitchen", budget),
        model_settings=model_settings,
    )
    booking_agent_tool = _counted_agent_tool(
        booking_agent,
        "booking_specialist",
        "Delegate a complete booking request for the logged-in guest. The specialist has only booking tools.",
        budget,
        budget.limits.specialist_turns,
    )
    kitchen_agent_tool = _counted_agent_tool(
        kitchen_agent,
        "kitchen_specialist",
        "Delegate a complete kitchen request for the logged-in guest. The specialist has only kitchen tools.",
        budget,
        budget.limits.specialist_turns,
    )
    orchestrator = Agent(
        name="Hostel Concierge Orchestrator",
        instructions=(
            "You are the only agent that speaks to the guest. Route booking requests to "
            "booking_specialist and kitchen requests to kitchen_specialist. Use both for "
            "requests spanning both areas (for example checkout timing together with food) and "
            "combine their confirmed results. Always call both specialists for such requests, "
            "even if one of them declines part of it. Each delegated "
            "input must be a complete instruction because specialists do not see this chat. "
            "Ask a concise clarification when an action or order is underspecified. Decline "
            "unrelated requests. Relay approval requests and rejections plainly. Never say a "
            "request was forwarded, scheduled, or prepared unless a specialist confirms it."
        ),
        tools=[booking_agent_tool, kitchen_agent_tool],
        model=BudgetedModel(model, "orchestrator", budget),
        model_settings=model_settings,
    )
    return AgentTeam(orchestrator=orchestrator, booking=booking_agent, kitchen=kitchen_agent)