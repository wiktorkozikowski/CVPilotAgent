# Course deliverables

The first two meeting labels group the existing work by function. The original
assignment sheets for those meetings were unavailable.

| Meeting | Deliverable | Implementation and evidence |
|---|---|---|
| 1 | Profile, tools and agent loop | [Agent](src/agent_project/agent.py), [profile tools](src/agent_project/profile_tools.py), [tests](tests/test_agent.py) |
| 2 | MCP, confirmation and limits | [MCP](src/agent_project/mcp_server.py), [flow tests](tests/test_agent_flow.py), [validation](tests/test_tool_validation.py) |
| 3 | Four search decisions and citation checks | [Graph](src/agent_project/workflow.py), [routing tests](tests/test_workflow.py), [index](docs/baza-ofert.md) |
| 3 | Seven answerable and three unsupported queries | [Fixed cases](tests/evaluate_search.py), [baseline](evidence/search/baseline.json), [results and traces](evidence/search/), [failure analysis](docs/report.pdf) |
| 4 | Image-dependent profile changes | [Proposal](src/agent_project/cv_import.py), [worker](src/agent_project/cv_merge.py), [regressions](tests/test_cv_import.py) |
| 4 | Five normal and five adversarial images | [Cases](tests/evaluate_cv.py), [live](evidence/cv_results.json), [replay](evidence/cv_replay.json), [before and after](docs/cv-import.md) |
| 4 | Twelve model requests, retries included | [Budget](src/agent_project/llm.py), [cross-node test](tests/test_workflow.py) |
| 5 | Report and trust boundary | [Report](docs/report.pdf), [diagram](evidence/diagram.md) |

## Reproduction

Run the commands in [README](README.md) from the project root.
The live search summary and ten case traces reflect the latest run. Archived
search runs 2, 3 and 4 use the same code and inputs. The first corrected run
was overwritten before archiving. CV runs 1 to 3 contain the live decisions.
The scripted replay exercises the validator and worker independently.
Older top-level JSONL demo files predate the workflow and are historical only.
