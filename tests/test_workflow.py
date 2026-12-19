import json

import pytest

from agent_project.llm import MockClient, _reserve_request
from agent_project.models import Profile
from agent_project.workflow import search_graph

PROFILE = Profile(name="Example", location="London", skills=["SQL"])


def reply(decision, **kwargs):
    args = {
        "route": {"decision": decision, **kwargs},
        "ratings": [{"offer": "o1", "score": 8, "reason": "Matches."}],
    }
    return {"tool_calls": [{"name": "rate_offers", "arguments": json.dumps(args)}]}


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (reply("ask_user", clarify="location"), "ask_user"),
        (reply("missing_evidence"), "missing_evidence"),
        (reply("answer", citations=["o1", "o99"]), "missing_evidence"),
        (reply("answer", citations=["o1"]), "answer"),
    ],
)
def test_routes(response, expected, tmp_path, offer_db):
    result = search_graph(
        MockClient([response]), PROFILE, offer_db, 2, tmp_path / "run", "SQL"
    )
    assert result["decision"] == expected
    assert bool(result["selected"]) == (expected == "answer")


def test_search_again(tmp_path, offer_db):
    client = MockClient(
        [reply("search_again", query="BI"), reply("answer", citations=["o1"])]
    )
    trace = tmp_path / "run"
    result = search_graph(client, PROFILE, offer_db, 2, trace, "SQL")
    assert result["attempts"] == 2
    assert result["decision"] == "answer"
    events = [json.loads(line) for line in trace.read_text("utf8").splitlines()]
    assert [e["payload"]["query"] for e in events if e["event"] == "retrieval"] == [
        "SQL",
        "BI",
    ]


def test_retries_share_provider_budget(tmp_path, offer_db):
    class ExpensiveClient:
        def complete(self, messages, tools):
            for _ in range(7):
                _reserve_request()
            return reply("search_again", query="another query")

    with pytest.raises(RuntimeError, match="Step limit"):
        search_graph(ExpensiveClient(), PROFILE, offer_db, 2, tmp_path / "run", "SQL")


def test_reason_cannot_supply_external_citations(tmp_path, offer_db):
    response = reply("answer", citations=["o1"])
    call = response["tool_calls"][0]
    call["arguments"] = call["arguments"].replace(
        "Matches.", "See [o99] https://invalid.example"
    )
    result = search_graph(
        MockClient([response]), PROFILE, offer_db, 1, tmp_path / "run"
    )
    reason = result["selected"][0][1]["reason"]
    assert "o99" not in reason and "https" not in reason


def test_empty_profile_asks_before_retrieval(tmp_path, offer_db):
    empty = Profile(name="Example", location="London")
    result = search_graph(MockClient([]), empty, offer_db, 1, tmp_path / "run")
    assert result["decision"] == "ask_user"
    assert not offer_db.limits
