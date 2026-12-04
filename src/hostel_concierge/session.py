"""Per-guest conversation history and approval pause/resume handling."""

import json
from dataclasses import dataclass
from typing import Any, Mapping

from agents import RunState, Runner
from agents.items import ToolApprovalItem, TResponseInputItem

from hostel_concierge.agents.team import (
    AgentTeam,
    RequestBudget,
    RequestLimits,
    RequestLimitExceeded,
    build_agent_team,
)
from hostel_concierge.mcp.client_policy import GuestContext
from hostel_concierge.mcp.specialist_client import SpecialistMCPClient
from hostel_concierge.providers import ModelRuntime


@dataclass(frozen=True)
class ApprovalPrompt:
    approval_id: str
    agent_name: str
    tool_name: str
    description: str


@dataclass(frozen=True)
class ChatTurn:
    text: str | None
    approvals: tuple[ApprovalPrompt, ...] = ()
    trace_events: tuple[dict[str, Any], ...] = ()


def serialize_run_items(items: list[Any]) -> list[dict[str, Any]]:
    events = []
    for item in items:
        event: dict[str, Any] = {
            "type": getattr(item, "type", type(item).__name__),
        }
        agent = getattr(item, "agent", None)
        if agent is not None:
            event["agent"] = getattr(agent, "name", str(agent))
        for field in ("tool_name", "output", "name", "arguments"):
            value = getattr(item, field, None)
            if value is not None:
                event[field] = str(value)
        raw_item = getattr(item, "raw_item", None)
        if isinstance(raw_item, dict):
            event["raw_item"] = raw_item
        elif hasattr(raw_item, "model_dump"):
            event["raw_item"] = raw_item.model_dump(mode="json", exclude_none=True)
        events.append(event)
    return events


def describe_approval(item: ToolApprovalItem, room: str, index: int = 0) -> ApprovalPrompt:
    tool_name = item.name or "unknown tool"
    try:
        arguments = json.loads(item.arguments or "{}")
    except json.JSONDecodeError:
        arguments = {}

    if tool_name == "booking_propose_action":
        action = arguments.get("action", "booking action").replace("-", " ")
        description = f"{action.title()} for room {room}"
    elif tool_name == "kitchen_propose_order":
        items = arguments.get("items", [])
        order_lines = [
            f"{line.get('quantity', 1)} x {line.get('item_id', 'unknown item')}"
            for line in items
            if isinstance(line, dict)
        ]
        description = f"Kitchen order for room {room}: {', '.join(order_lines) or 'details unavailable'}"
    else:
        description = f"{tool_name} for room {room}: {arguments}"

    return ApprovalPrompt(
        approval_id=item.call_id or str(index),
        agent_name=item.agent.name,
        tool_name=tool_name,
        description=description,
    )


class HostelConciergeSession:
    def __init__(
        self,
        guest_context: GuestContext,
        model_runtime: ModelRuntime,
        mcp_server: Any,
        limits: RequestLimits | None = None,
    ) -> None:
        self.guest_context = guest_context
        self.model_runtime = model_runtime
        self.mcp_server = mcp_server
        self.limits = limits or RequestLimits()
        self.history: list[TResponseInputItem] = []
        self._booking_client: SpecialistMCPClient | None = None
        self._kitchen_client: SpecialistMCPClient | None = None
        self._pending_state: RunState[Any] | None = None
        self._pending_items: list[ToolApprovalItem] = []
        self._pending_team: AgentTeam | None = None
        self._budget: RequestBudget | None = None
        self._emitted_events = 0

    async def __aenter__(self) -> "HostelConciergeSession":
        self._booking_client = SpecialistMCPClient(
            "booking", self.guest_context, self.mcp_server
        )
        self._kitchen_client = SpecialistMCPClient(
            "kitchen", self.guest_context, self.mcp_server
        )
        await self._booking_client.__aenter__()
        try:
            await self._kitchen_client.__aenter__()
        except Exception:
            await self._booking_client.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._kitchen_client is not None:
            await self._kitchen_client.__aexit__(exc_type, exc, traceback)
        if self._booking_client is not None:
            await self._booking_client.__aexit__(exc_type, exc, traceback)

    async def send(self, message: str) -> ChatTurn:
        if self._pending_state is not None:
            raise RuntimeError("Resolve the pending approval before sending another message.")
        if not message.strip():
            return ChatTurn(text="Please enter a message.")
        team, budget = self._build_team()
        self._budget = budget
        self._emitted_events = 0
        self._pending_team = team
        try:
            result = await Runner.run(
                team.orchestrator,
                [*self.history, {"role": "user", "content": message}],
                max_turns=self.limits.orchestrator_turns,
            )
        except RequestLimitExceeded as error:
            self._clear_pending()
            return ChatTurn(text=f"I reached a request limit and stopped: {error}")
        return self._finish_turn(result, team)

    async def resolve_approvals(self, decisions: Mapping[str, bool]) -> ChatTurn:
        if self._pending_state is None or self._pending_team is None:
            raise RuntimeError("There is no pending approval to resolve.")

        state = self._pending_state
        pending_items = self._pending_items
        team = self._pending_team
        self._clear_pending()

        for index, item in enumerate(pending_items):
            prompt = describe_approval(item, self.guest_context.room, index)
            if decisions.get(prompt.approval_id, False):
                state.approve(item)
            else:
                state.reject(
                    item,
                    rejection_message="The guest rejected this requested action.",
                )

        try:
            result = await Runner.run(
                team.orchestrator,
                state,
                max_turns=self.limits.orchestrator_turns,
            )
        except RequestLimitExceeded as error:
            return ChatTurn(text=f"I reached a request limit and stopped: {error}")
        return self._finish_turn(result, team)

    def _build_team(self) -> tuple[AgentTeam, RequestBudget]:
        if self._booking_client is None or self._kitchen_client is None:
            raise RuntimeError("Enter the session before sending messages.")
        budget = RequestBudget(self.limits)
        team = build_agent_team(
            self.model_runtime.model,
            self.model_runtime.model_settings,
            self._booking_client,
            self._kitchen_client,
            budget,
        )
        return team, budget

    def _finish_turn(self, result: Any, team: AgentTeam) -> ChatTurn:
        interruptions = list(result.interruptions)
        nested_events: list[dict[str, Any]] = []
        if self._budget is not None:
            nested_events = self._budget.events[self._emitted_events :]
            self._emitted_events = len(self._budget.events)
        trace_events = (*serialize_run_items(result.new_items), *nested_events)
        if interruptions:
            self._pending_state = result.to_state()
            self._pending_items = interruptions
            self._pending_team = team
            approval_prompts = tuple(
                describe_approval(item, self.guest_context.room, index)
                for index, item in enumerate(interruptions)
            )
            return ChatTurn(
                text=None,
                approvals=approval_prompts,
                trace_events=trace_events,
            )

        self.history = result.to_input_list()
        self._clear_pending()
        return ChatTurn(
            text=str(result.final_output),
            approvals=(),
            trace_events=trace_events,
        )

    def _clear_pending(self) -> None:
        self._pending_state = None
        self._pending_items = []
        self._pending_team = None