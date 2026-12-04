"""Run the Hostel Concierge in a local terminal."""

import argparse
import asyncio
import sys

from mcp.client.stdio import StdioServerParameters

from hostel_concierge.data import get_guest
from hostel_concierge.agents.team import RequestLimits
from hostel_concierge.mcp.client_policy import GuestContext
from hostel_concierge.providers import (
    LLMConfigurationError,
    TASK1_ROOT,
    create_model_runtime,
    load_llm_settings,
)
from hostel_concierge.session import HostelConciergeSession


def _approval_decision(prompt: str) -> bool:
    answer = input(f"{prompt}. Approve? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


async def _run(guest_id: str, limits: RequestLimits) -> None:
    try:
        guest = get_guest(guest_id)
        settings = load_llm_settings()
    except (LookupError, LLMConfigurationError) as error:
        print(error)
        return

    runtime = create_model_runtime(settings)
    context = GuestContext(guest_id=guest["guest_id"], room=guest["room"])
    mcp_server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hostel_concierge.mcp.server"],
        cwd=str(TASK1_ROOT),
    )
    try:
        async with HostelConciergeSession(context, runtime, mcp_server, limits) as session:
            print(f"Sunrise Hostel Concierge (room {context.room}). Type 'quit' to exit.")
            while True:
                message = input("You: ").strip()
                if message.lower() in {"quit", "exit"}:
                    break
                turn = await session.send(message)
                while turn.approvals:
                    decisions = {
                        prompt.approval_id: _approval_decision(prompt.description)
                        for prompt in turn.approvals
                    }
                    turn = await session.resolve_approvals(decisions)
                if turn.text:
                    print(f"Concierge: {turn.text}")
    finally:
        await runtime.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the mock Hostel Concierge.")
    parser.add_argument("--guest-id", default="guest-305", help="App-provided mock guest identity")
    parser.add_argument("--model-call-limit", type=int, default=6)
    parser.add_argument("--tool-call-limit", type=int, default=2)
    arguments = parser.parse_args()
    if arguments.model_call_limit < 1 or arguments.tool_call_limit < 1:
        parser.error("call limits must be positive integers")
    limits = RequestLimits(
        model_calls_per_agent=arguments.model_call_limit,
        tool_calls_per_tool=arguments.tool_call_limit,
    )
    asyncio.run(_run(arguments.guest_id, limits))


if __name__ == "__main__":
    main()