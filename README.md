# Task 1: Hostel Concierge

A multi-agent concierge for the fictional Sunrise Hostel. A guest talks to one orchestrator agent, which delegates to a Booking specialist and a Kitchen specialist. Each specialist has its own tools, served over MCP. All data is mock data. The app supplies the guest's ID and room; the model cannot supply or change them, and the guest cannot override them by typing.

## How it works

- **Orchestrator:** the only agent the guest talks to, and the only one that keeps chat history. It has no business tools; it calls the two specialists as tools and combines their answers.
- **Specialists:** Booking shows the guest's own booking and requests check-in or check-out. Kitchen shows hours, menu and stock and places orders. Each gets only its own two MCP tools (`mcp/client_policy.py`).
- **MCP server:** four tools over stdio, built with the official Python MCP SDK (`mcp/server.py`).
- **Approval:** check-in, check-out and kitchen orders pause for the guest. The check that decides whether to pause runs in code, and an invalid request (closed kitchen, no stock, wrong booking status) is refused without asking. A pending approval pauses the whole conversation and resumes the same run after the guest decides (`session.py`).
- **Limits:** every agent has a model-call cap and every tool, including each specialist, has a per-request call cap. Defaults are 6 model calls per agent and 2 calls per tool. Hitting a cap ends the request with a clear message.
- **Another room:** a request for another room's booking or order is blocked because the room comes from app context, not from the model.

## Project layout

```text
src/hostel_concierge/
  agents/team.py       orchestrator, specialists, request limits
  mcp/                 MCP server, tool allow-lists, specialist client
  data.py, services.py mock data access and booking/kitchen rules
  session.py           chat history and approval pause/resume
  providers.py         model provider settings (Groq by default)
data/                  mock guests, menu, kitchen hours, reference prompts
tests/                 unit and integration tests
scripts/               reference prompt runner that writes the traces
traces/                saved R1-R7 traces from live runs
design_note.md         design note
```

## Status

The code, mock data, tests, R1-R7 traces and design note are included. The demo video is a separate deliverable and is intentionally not stored in this repository.

Mock booking status and stock changes live in memory and reset when the app restarts.

## Known limitations

- The checkout tool records the change immediately and stores no time. In R2 and R5 the model's final wording still repeats "7 am" even though the tool says no time is stored. Fixing this properly needs a code check on the final reply.
- The model is a small one (`openai/gpt-oss-20b`), so wording varies from run to run and live runs on the free tier are slow.

## Setup

Requires Python 3.11 or newer.

Copy `.env.example` to `.env` and put your Groq key in `GROQ_API_KEY`. The example already sets the model and temperature. Generic `LLM_MODEL` and `LLM_TEMPERATURE` values override the provider-specific ones. Keep the key local; `.env` is excluded from Git and must never be committed or pasted into chat.

The provider factory uses the OpenAI Agents SDK over Chat Completions. Switch providers through environment settings, without changing agent code:

- `LLM_PROVIDER=groq` uses `GROQ_API_KEY` and Groq's compatible endpoint.
- `LLM_PROVIDER=openai` uses `OPENAI_API_KEY` and OpenAI's endpoint.
- `LLM_PROVIDER=openai-compatible` uses `LLM_API_KEY` and requires `LLM_BASE_URL`.

From this directory, install the package and dependencies:

```powershell
python -m pip install -e .
```

Run the tests:

```powershell
python -m unittest discover -s tests -v
```

Start the local concierge chat (defaults to mock guest `guest-305`, room 305):

```powershell
python -m hostel_concierge
```

Adjust the request limits with `--model-call-limit` and `--tool-call-limit`. For example, `--model-call-limit 1` shows a delegated request being stopped by the cap.

Run the R1-R7 prompts and save JSON traces to `traces/`. Pass scenario IDs to rerun only some of them. Live runs are slow, so a few IDs at a time is easier:

```powershell
python scripts/run_reference_prompts.py
python scripts/run_reference_prompts.py R2 R5
```

The runner stops at once with a clear message if the provider rejects the key. The R2, R3 and R5 traces auto-approve their actions so the approval path is recorded; each scenario starts from fresh mock data.

The app starts the MCP server over stdio for its specialist clients. To connect the server separately from VS Code, use the workspace-level `.vscode/mcp.json` entry.