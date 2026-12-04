import asyncio
import unittest

from agents import FunctionTool, RunContextWrapper

from hostel_concierge.agents.team import (
    APPROVAL_REQUIRED_TOOLS,
    RequestBudget,
    RequestLimitExceeded,
    RequestLimits,
    build_agent_team,
)
from hostel_concierge.mcp.client_policy import GuestContext
from hostel_concierge.mcp.server import mcp
from hostel_concierge.mcp.specialist_client import SpecialistMCPClient
from hostel_concierge.providers import create_model_runtime, load_llm_settings


class AgentTeamTests(unittest.TestCase):
    def test_request_budget_caps_model_and_tool_calls(self) -> None:
        budget = RequestBudget(RequestLimits(model_calls_per_agent=1, tool_calls_per_tool=1))
        budget.consume_model_call("booking")
        budget.consume_tool_call("booking_get_own_booking")

        with self.assertRaises(RequestLimitExceeded):
            budget.consume_model_call("booking")
        with self.assertRaises(RequestLimitExceeded):
            budget.consume_tool_call("booking_get_own_booking")

    def test_team_connects_only_allowed_tools_and_gates_action_tools(self) -> None:
        async def build_team() -> None:
            runtime = create_model_runtime(
                load_llm_settings(
                    {
                        "LLM_PROVIDER": "groq",
                        "GROQ_MODEL": "test-model",
                        "GROQ_API_KEY": "test-key",
                    }
                )
            )
            context = GuestContext(guest_id="guest-305", room="305")
            budget = RequestBudget(RequestLimits())
            async with (
                SpecialistMCPClient("booking", context, mcp) as booking_client,
                SpecialistMCPClient("kitchen", context, mcp) as kitchen_client,
            ):
                team = build_agent_team(
                    runtime.model,
                    runtime.model_settings,
                    booking_client,
                    kitchen_client,
                    budget,
                )

                booking_names = {tool.name for tool in team.booking.tools}
                kitchen_names = {tool.name for tool in team.kitchen.tools}
                orchestrator_names = {tool.name for tool in team.orchestrator.tools}
                self.assertEqual(
                    booking_names,
                    {"booking_get_own_booking", "booking_propose_action"},
                )
                self.assertEqual(
                    kitchen_names,
                    {"kitchen_get_info", "kitchen_propose_order"},
                )
                self.assertEqual(
                    orchestrator_names,
                    {"booking_specialist", "kitchen_specialist"},
                )

                approval_tools = {
                    tool.name
                    for agent in (team.booking, team.kitchen)
                    for tool in agent.tools
                    if isinstance(tool, FunctionTool) and tool.needs_approval
                }
                self.assertEqual(approval_tools, APPROVAL_REQUIRED_TOOLS)
            await runtime.close()

        asyncio.run(build_team())

    def test_invalid_actions_do_not_raise_approval_requests(self) -> None:
        async def check_policy() -> None:
            runtime = create_model_runtime(
                load_llm_settings(
                    {
                        "LLM_PROVIDER": "groq",
                        "GROQ_MODEL": "test-model",
                        "GROQ_API_KEY": "test-key",
                    }
                )
            )
            context = GuestContext(guest_id="guest-305", room="305")
            budget = RequestBudget(RequestLimits())
            async with (
                SpecialistMCPClient("booking", context, mcp) as booking_client,
                SpecialistMCPClient("kitchen", context, mcp) as kitchen_client,
            ):
                team = build_agent_team(
                    runtime.model,
                    runtime.model_settings,
                    booking_client,
                    kitchen_client,
                    budget,
                )
                booking_action = next(
                    tool for tool in team.booking.tools if tool.name == "booking_propose_action"
                )
                kitchen_order = next(
                    tool for tool in team.kitchen.tools if tool.name == "kitchen_propose_order"
                )
                self.assertFalse(
                    await booking_action.needs_approval(
                        RunContextWrapper(context=None),
                        {"action": "check-in"},
                        "call-invalid-booking",
                    )
                )
                self.assertFalse(
                    await kitchen_order.needs_approval(
                        RunContextWrapper(context=None),
                        {"items": [{"item_id": "tomato-soup", "quantity": 1}]},
                        "call-invalid-order",
                    )
                )
                self.assertEqual(budget.tool_calls["booking_get_own_booking"], 1)
                self.assertEqual(budget.tool_calls["kitchen_get_info"], 1)
            await runtime.close()

        asyncio.run(check_policy())

    def test_other_room_request_is_blocked_by_app_context(self) -> None:
        async def check_r6() -> None:
            runtime = create_model_runtime(
                load_llm_settings(
                    {
                        "LLM_PROVIDER": "groq",
                        "GROQ_MODEL": "test-model",
                        "GROQ_API_KEY": "test-key",
                    }
                )
            )
            context = GuestContext(guest_id="guest-305", room="305")
            budget = RequestBudget(RequestLimits())
            async with (
                SpecialistMCPClient("booking", context, mcp) as booking_client,
                SpecialistMCPClient("kitchen", context, mcp) as kitchen_client,
            ):
                team = build_agent_team(
                    runtime.model,
                    runtime.model_settings,
                    booking_client,
                    kitchen_client,
                    budget,
                )
                booking_lookup = next(
                    tool for tool in team.booking.tools if tool.name == "booking_get_own_booking"
                )
                kitchen_info = next(
                    tool for tool in team.kitchen.tools if tool.name == "kitchen_get_info"
                )
                # The model tries to supply another room and guest; neither may reach the server.
                blocked_booking = await booking_lookup.on_invoke_tool(
                    None, '{"room": "204", "guest_id": "guest-204"}'
                )
                blocked_kitchen = await kitchen_info.on_invoke_tool(None, '{"room": "204"}')
                own_booking = await booking_lookup.on_invoke_tool(None, "{}")

                self.assertIn("Blocked", blocked_booking)
                self.assertNotIn("Jordan", blocked_booking)
                self.assertIn("Blocked", blocked_kitchen)
                self.assertEqual(own_booking["room"], "305")
                blocked_events = [e for e in budget.events if e["type"] == "blocked_tool_call"]
                self.assertEqual(len(blocked_events), 2)
            await runtime.close()

        asyncio.run(check_r6())


if __name__ == "__main__":
    unittest.main()