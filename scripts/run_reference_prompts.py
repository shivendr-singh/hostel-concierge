"""Run R1-R7 against the configured model and save local JSON traces."""

import asyncio
import json
import sys
from datetime import datetime, timezone

from openai import AuthenticationError

from mcp.client.stdio import StdioServerParameters

from hostel_concierge.agents.team import RequestLimits
from hostel_concierge.data import get_guest
from hostel_concierge.mcp.client_policy import GuestContext
from hostel_concierge.providers import (
    LLMConfigurationError,
    ModelRuntime,
    TASK1_ROOT,
    create_model_runtime,
    load_llm_settings,
)
from hostel_concierge.session import HostelConciergeSession


async def run_scenario(
    scenario: dict[str, object],
    context: GuestContext,
    runtime: ModelRuntime,
    server: StdioServerParameters,
) -> dict[str, object]:
    trace: dict[str, object] = {
        "scenario_id": scenario["id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": runtime.settings.provider,
        "model": runtime.settings.model_name,
        "guest_id": context.guest_id,
        "room": context.room,
        "steps": [],
    }
    async with HostelConciergeSession(context, runtime, server) as session:
        for message in scenario["messages"]:
            turn = await session.send(str(message))
            step: dict[str, object] = {
                "guest": message,
                "events": list(turn.trace_events),
                "approvals": [],
            }
            while turn.approvals:
                approvals = [
                    {
                        "approval_id": prompt.approval_id,
                        "agent": prompt.agent_name,
                        "tool": prompt.tool_name,
                        "description": prompt.description,
                    }
                    for prompt in turn.approvals
                ]
                step["approvals"] = approvals
                if not scenario["auto_approve"]:
                    step["pending_decision"] = True
                    break
                step["approval_decisions"] = {
                    prompt.approval_id: True for prompt in turn.approvals
                }
                turn = await session.resolve_approvals(step["approval_decisions"])
                step["events"].extend(turn.trace_events)
            step["assistant"] = turn.text
            trace["steps"].append(step)
    return trace


async def main() -> None:
    try:
        settings = load_llm_settings()
        guest = get_guest("guest-305")
    except (LLMConfigurationError, LookupError) as error:
        raise SystemExit(str(error)) from error

    context = GuestContext(guest_id=guest["guest_id"], room=guest["room"])
    runtime = create_model_runtime(settings)
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hostel_concierge.mcp.server"],
        cwd=str(TASK1_ROOT),
    )
    scenarios = json.loads((TASK1_ROOT / "data" / "reference_prompts.json").read_text(encoding="utf-8"))
    selected = {arg.upper() for arg in sys.argv[1:]}
    if selected:
        scenarios = [item for item in scenarios if item["id"] in selected]
    traces_dir = TASK1_ROOT / "traces"
    traces_dir.mkdir(exist_ok=True)
    try:
        try:
            await runtime.client.models.list()
        except AuthenticationError as error:
            raise SystemExit(
                f"{settings.provider} rejected the API credential (HTTP 401). "
                f"Replace {settings.provider.upper().replace('-', '_')}_API_KEY in task1/.env."
            ) from error

        for scenario in scenarios:
            print(f"Running {scenario['id']}...", flush=True)
            trace = await run_scenario(scenario, context, runtime, server)
            trace["expected"] = scenario["expected"]
            trace_path = traces_dir / f"{scenario['id']}.json"
            trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
            print(f"Saved {trace_path}", flush=True)
    finally:
        await runtime.close()


if __name__ == "__main__":
    asyncio.run(main())