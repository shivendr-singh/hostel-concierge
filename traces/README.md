# Reference Traces

Run `python scripts/run_reference_prompts.py` from the `task1` directory after setting a valid local provider key in `.env`. Pass scenario IDs (for example `R5 R6`) to rerun only those. The script saves one JSON trace per prompt (`R1.json` through `R7.json`), including the conversation steps, agent/tool events, MCP tool calls, approval decisions, and final responses.

The traces were generated live with the configured model. R2, R3, and R5 are auto-approved by the runner to capture their full approval paths; each scenario runs against fresh mock data. The R4 follow-up runs in one session.