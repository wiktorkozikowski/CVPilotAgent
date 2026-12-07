# Feedback — Designing AI Agents with LLMs and VLMs

Reviewed commit: `521124d`

- Meeting 3: add a LangGraph workflow where the agent decides whether to answer, search again, ask the user or report missing evidence, and check in code that it cites only retrieved offers. The main offer search is currently a fixed rank-then-rate pipeline.
- Meeting 3: add an evaluation set of at least 10 questions (3 intentionally unanswerable), report retrieval quality separately from answer quality, and analyse at least one failure.
- Meeting 4: add a visual path where an image changes the agent's decision through one Pydantic-validated action that Python checks before a sandboxed run. Evaluate it on fixed normal and malicious cases, and show one failure before and after a fix.
- Meeting 4: lower the per-run step limit to the course's 12 model steps.
- Meeting 5: add a report of at most two pages and a per-meeting deliverables index, and commit fixed cases, results and traces from the current app. Update the trust-boundary diagram to match the current tools and limits.
- All project work must be in English: translate the README, docs, diagram, system prompts, tool names and descriptions, and program messages that are in Polish.
