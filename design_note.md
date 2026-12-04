# Task 1 Design Note

## Why an orchestrator and two specialists?

The guest talks to one orchestrator, and that agent alone keeps the conversation history. It decides whether a request belongs to Booking, Kitchen, both, or neither, then gives each specialist a complete instruction because specialists do not see the guest chat. The delegation is in `src/hostel_concierge/agents/team.py`: Booking and Kitchen are wrapped with `Agent.as_tool()` and exposed to the orchestrator as tools.

One agent could have handled four tools, so this split is not about raw capacity. I chose it because the boundaries are enforceable: Booking only receives booking tools, Kitchen only receives kitchen tools, and a model mistake in one area cannot call the other area's tools. The trade-off is more model calls, which is why the request limits are part of the implementation.

## How are approval and tool access enforced?

The four business tools are served by the Python MCP server over stdio. `src/hostel_concierge/mcp/client_policy.py` defines each specialist's allow-list. The client adapter removes guest ID and room from the model-visible schemas, then injects both from app context. If a model still supplies another room or guest, the call is blocked; the server also verifies that the guest and room match.

The two action tools use the Agents SDK `needs_approval` hook, configured in `src/hostel_concierge/agents/team.py`. Code checks booking status, kitchen hours and stock before asking the guest to approve, so an impossible action is refused without an approval prompt. An approval from inside a specialist pauses the outer run; `src/hostel_concierge/session.py` keeps that state and resumes it after the decision. Rejections are reported as rejections, not successes.

A system prompt is guidance, not a permission boundary. The model can misunderstand or ignore it. The allow-list, context binding, validation and approval gate are code between the model and the operation, so the model cannot authorize a side effect by wording alone.

## How did I test the hard cases?

I tested the rules directly: unknown guest, wrong booking state, kitchen closed, item out of stock, and stock or booking changes after approval. MCP tests check stdio and verify that Booking cannot see Kitchen tools (and vice versa). Agent-team tests check approval preflight, model/tool call caps, and R6's attempt to use room 204; the supplied guest's room 305 remains the only context.

I ran R1-R7 against Groq and saved the live outputs in `traces/`. The traces exposed real issues, including the model asking for a room number and inventing menu details; I tightened the instructions and MCP-tool error handling and reran them. `npm test`'s equivalent here is the Task 1 Python unittest suite: 30 tests covering data rules, provider setup, MCP behavior, limits, and approval presentation.

One limitation remains visible in R2 and R5: checkout is recorded immediately and no time is stored, but the model sometimes repeats the requested 7 am as if it were scheduled. The tool result says no time is stored; the final wording still needs a code-level check. Mock state is in memory and resets when the app restarts.