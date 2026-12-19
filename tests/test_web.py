import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from conftest import DB_OFFERS, make_offer_db

from agent_project.llm import MockClient
from agent_project.models import Profile
from agent_project.profiles import save_profile
from agent_project.web import make_server

DATA = Path(__file__).resolve().parent.parent / "data"


def _reply(text=None, name=None, arguments=None):
    """A mock model reply: plain text, or one tool call when `name` is given."""
    calls = []
    if name is not None:
        calls.append(
            {
                "id": f"call_{name}",
                "name": name,
                "arguments": json.dumps(arguments or {}, ensure_ascii=False),
            }
        )
    return {
        "text": text,
        "tool_calls": calls,
        "usage": {"cost": 0.001},
        "latency_ms": 0,
        "provider": "TestProvider",
        "model": "test-model",
    }


@pytest.fixture
def start_server(tmp_path):
    servers = []

    def start(responses, offer_db=None, auth=None):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        shutil.copy(DATA / "job_offers.json", data_dir / "job_offers.json")
        (data_dir / "profiles").mkdir()
        shutil.copy(DATA / "profile.json", data_dir / "profiles" / "jan.json")
        # One client for all requests, so replies are used up in order.
        client = MockClient(responses)
        httpd = make_server(
            port=0,
            data_dir=data_dir,
            client_factory=lambda: client,
            offer_db=offer_db,
            auth=auth,
            secure_cookie=False,
        )
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}", tmp_path

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def server(start_server):
    return start_server([_reply("I found matches.")])


def _rate(*ratings):
    """A mock reply of the offer rater: (number, rating, reason) per offer."""
    return _reply(
        name="rate_offers",
        arguments={
            "ratings": [
                {"offer": number, "score": fit, "reason": reason}
                for number, fit, reason in ratings
            ]
        },
    )


def _request(url, method="GET", body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def test_index_page_is_served(server) -> None:
    base, _ = server
    with urllib.request.urlopen(base + "/", timeout=10) as res:
        html = res.read().decode("utf-8")
    assert "Build your profile in a chat" in html
    assert 'id="chat-input"' in html
    assert "Dodaj profil" not in html
    assert "Search matches" not in html
    assert 'id="pv-profiles"' in html
    assert "Create profile" in html


def test_lists_saved_profiles(server) -> None:
    base, _ = server
    status, data = _request(base + "/api/profiles")
    assert status == 200
    assert [p["id"] for p in data["profiles"]] == ["jan"]


def test_chat_message_saves_fields_to_draft(start_server) -> None:
    base, tmp_path = start_server(
        [
            _reply(
                name="save_profile_fields",
                arguments={"name": "Anna Nowak", "location": "Kraków"},
            ),
            _reply(text="Which roles interest you?"),
        ]
    )
    status, data = _request(
        base + "/api/chat/message",
        "POST",
        {"message": "My name is Anna Nowak, I live in Kraków."},
    )
    assert status == 200
    assert data["answer"] == "Which roles interest you?"
    assert data["draft"]["name"] == "Anna Nowak"
    assert data["missing_fields"] == ["target_roles", "skills"]

    status, state = _request(base + "/api/chat")
    assert [m["role"] for m in state["messages"]] == ["user", "assistant"]
    assert state["missing_fields"] == ["target_roles", "skills"]


def test_chat_rejects_empty_message(server) -> None:
    base, _ = server
    status, data = _request(base + "/api/chat/message", "POST", {"message": "   "})
    assert status == 400
    assert data["error"]


def test_failed_chat_turn_leaves_no_half_turn(start_server) -> None:
    base, _ = start_server([])  # the mock has no replies, so the run fails
    status, _ = _request(base + "/api/chat/message", "POST", {"message": "Hi"})
    assert status == 502
    _, state = _request(base + "/api/chat")
    assert state["messages"] == []


def test_confirm_is_refused_until_fields_are_complete(start_server) -> None:
    base, tmp_path = start_server(
        [
            _reply(name="save_profile_fields", arguments={"name": "Anna Nowak"}),
            _reply(text="Jaki masz adres?"),
        ]
    )
    _request(base + "/api/chat/message", "POST", {"message": "Jestem Anna Nowak."})

    status, data = _request(base + "/api/chat/confirm", "POST", {})

    assert status == 400
    assert "skills" in data["missing_fields"]
    assert not (tmp_path / "data" / "profiles" / "anna-nowak.json").exists()


def test_model_cannot_save_profile_by_itself(start_server) -> None:
    complete = {
        "name": "Anna Nowak",
        "location": "Kraków",
        "target_roles": ["Data Analyst"],
        "skills": ["SQL"],
    }
    base, tmp_path = start_server(
        [
            _reply(name="save_profile_fields", arguments=complete),
            # The model asks to save; the server must refuse without a click.
            _reply(name="confirm_profile", arguments={"confirmed": True}),
            _reply(text="Click 'Confirm profile' to save."),
        ]
    )

    status, data = _request(
        base + "/api/chat/message", "POST", {"message": "Yes, everything is right."}
    )

    assert status == 200
    assert data["answer"] == "Click 'Confirm profile' to save."
    assert not (tmp_path / "data" / "profiles" / "anna-nowak.json").exists()
    assert (tmp_path / "data" / "profile_draft.json").exists()


def test_page_can_remove_one_item_from_the_draft(start_server) -> None:
    base, tmp_path = start_server(
        [
            _reply(
                name="save_profile_fields",
                arguments={
                    "name": "Anna Nowak",
                    "location": "Kraków",
                    "target_roles": ["Data Analyst"],
                    "skills": ["SQL", "Excel"],
                },
            ),
            _reply(text="Dobrze."),
        ]
    )
    _request(base + "/api/chat/message", "POST", {"message": "SQL i Excel."})

    status, data = _request(
        base + "/api/profile/remove", "POST", {"section": "skills", "index": 0}
    )

    assert status == 200
    assert data["draft"]["skills"] == ["Excel"]
    status, _ = _request(
        base + "/api/profile/remove", "POST", {"section": "skills", "index": 9}
    )
    assert status == 404
    status, _ = _request(
        base + "/api/profile/remove", "POST", {"section": "name", "index": 0}
    )
    assert status == 400


ANNA = {
    "name": "Anna Nowak",
    "location": "Kraków",
    "target_roles": ["Data Analyst"],
    "skills": ["SQL"],
}


def test_confirm_button_saves_profile_and_keeps_chat(start_server) -> None:
    base, tmp_path = start_server(
        [
            _reply(name="save_profile_fields", arguments=ANNA),
            _reply(text="Oto podsumowanie profilu."),
        ]
    )
    _request(base + "/api/chat/message", "POST", {"message": "Anna, Kraków, SQL."})

    status, data = _request(base + "/api/chat/confirm", "POST", {})

    assert status == 200
    assert data["profile_id"] == "anna-nowak"
    saved = json.loads(
        (tmp_path / "data" / "profiles" / "anna-nowak.json").read_text("utf-8")
    )
    assert saved["skills"] == ["SQL"]
    _, state = _request(base + "/api/chat")
    # The chat goes on with an offer to search; the panel still shows the profile.
    assert [m["role"] for m in state["messages"]] == ["user", "assistant", "assistant"]
    assert "Search offers" in state["messages"][-1]["text"]
    assert state["profile_id"] == "anna-nowak"
    assert state["draft"]["name"] == "Anna Nowak"


def test_second_confirm_updates_the_same_profile(start_server) -> None:
    base, tmp_path = start_server(
        [
            _reply(name="save_profile_fields", arguments=ANNA),
            _reply(text="Gotowe."),
            _reply(
                name="add_profile_items",
                arguments={"section": "skills", "items": ["Excel"]},
            ),
            _reply(text="I added Excel."),
        ]
    )
    _request(base + "/api/chat/message", "POST", {"message": "Anna, Kraków, SQL."})
    _request(base + "/api/chat/confirm", "POST", {})
    _request(base + "/api/chat/message", "POST", {"message": "I also know Excel."})

    status, data = _request(base + "/api/chat/confirm", "POST", {})

    assert status == 200
    assert data["profile_id"] == "anna-nowak"
    profiles = tmp_path / "data" / "profiles"
    assert not (profiles / "anna-nowak-2.json").exists()
    saved = json.loads((profiles / "anna-nowak.json").read_text("utf-8"))
    assert saved["skills"] == ["SQL", "Excel"]


def test_chat_model_searches_offers_for_saved_profile(start_server) -> None:
    fake = make_offer_db(DB_OFFERS[:1])
    base, _ = start_server(
        [
            _reply(name="save_profile_fields", arguments=ANNA),
            _reply(text="Gotowe."),
            _reply(name="search_offers", arguments={"limit": 3}),
            _reply(text="The offers are in the table on the right."),
        ],
        offer_db=fake,
    )
    _request(base + "/api/chat/message", "POST", {"message": "Anna, Kraków, SQL."})
    _request(base + "/api/chat/confirm", "POST", {})

    status, data = _request(base + "/api/chat/message", "POST", {"message": "3 oferty"})

    assert status == 200
    assert data["answer"] == "The offers are in the table on the right."
    assert data["search"]["profile_id"] == "anna-nowak"
    assert [m["id"] for m in data["search"]["matches"]] == ["justjoin:remote-analyst"]
    assert fake.limits == [3]
    # A reload shows the same offers.
    _, state = _request(base + "/api/chat")
    assert state["search"] == data["search"]


def test_loading_a_saved_profile_starts_a_chat_around_it(start_server) -> None:
    fake = make_offer_db(DB_OFFERS[:1])
    base, tmp_path = start_server(
        [
            _reply(name="search_offers", arguments={"limit": 2}),
            _reply(text="The offers are on the right."),
            _reply(
                name="add_profile_items",
                arguments={"section": "skills", "items": ["Tableau"]},
            ),
            _reply(text="I added Tableau."),
        ],
        offer_db=fake,
    )

    status, data = _request(base + "/api/chat/load", "POST", {"profile_id": "jan"})

    assert status == 200
    assert data["profile_id"] == "jan"
    assert data["draft"]["name"] == "Jan Example"
    assert data["missing_fields"] == []
    assert [m["role"] for m in data["messages"]] == ["assistant"]
    assert "Jan Example" in data["messages"][0]["text"]

    # The chat can search for the loaded profile right away.
    status, data = _request(base + "/api/chat/message", "POST", {"message": "2 oferty"})
    assert data["search"]["profile_id"] == "jan"
    assert fake.limits == [2]

    # Saving after an edit overwrites the loaded profile, not a new file.
    _request(base + "/api/chat/message", "POST", {"message": "Znam Tableau."})
    status, data = _request(base + "/api/chat/confirm", "POST", {})
    assert data["profile_id"] == "jan"
    saved = json.loads((tmp_path / "data" / "profiles" / "jan.json").read_text("utf-8"))
    assert "Tableau" in saved["skills"]
    assert sorted(p.name for p in (tmp_path / "data" / "profiles").iterdir()) == [
        "jan.json"
    ]


def test_page_edits_the_draft_by_hand(server) -> None:
    base, _ = server
    _request(base + "/api/chat/load", "POST", {"profile_id": "jan"})

    def edit(body):
        return _request(base + "/api/profile/edit", "POST", body)

    status, data = edit(
        {
            "action": "fields",
            "fields": {
                "location": "Poznań",
                "email": None,
                "seniority": ["junior", "mid"],
                "salary_expectation": {"min": 6000},
            },
        }
    )
    assert status == 200
    assert data["draft"]["location"] == "Poznań"
    assert "email" not in data["draft"]
    assert data["draft"]["seniority"] == ["junior", "mid"]
    assert data["draft"]["salary_expectation"]["currency"] == "PLN"

    status, data = edit({"action": "fields", "fields": {"email": "zly-adres"}})
    assert status == 400
    assert "email" in data["error"]

    skills = data and _request(base + "/api/chat")[1]["draft"]["skills"]
    status, data = edit(
        {"action": "replace_item", "section": "skills", "index": 0, "value": "Pyton 3"}
    )
    assert status == 200
    assert data["draft"]["skills"][0] == "Pyton 3"
    status, _ = edit(
        {"action": "replace_item", "section": "skills", "index": 1, "value": "pyton 3"}
    )
    assert status == 400  # already on the list
    status, _ = edit(
        {"action": "replace_item", "section": "skills", "index": 99, "value": "X"}
    )
    assert status == 404

    status, data = edit(
        {"action": "add_items", "section": "skills", "items": ["Figma"]}
    )
    assert data["draft"]["skills"][-1] == "Figma"
    assert len(data["draft"]["skills"]) == len(skills) + 1

    job = {"company": "Studio", "position": "Projektant", "start": "2024-01"}
    status, data = edit({"action": "entry", "section": "experience", "entry": job})
    assert status == 200
    index = len(data["draft"]["experience"]) - 1
    status, data = edit(
        {
            "action": "entry",
            "section": "experience",
            "index": index,
            "entry": {**job, "end": "present", "description": ["Meble"]},
        }
    )
    assert status == 200
    assert data["draft"]["experience"][index]["description"] == ["Meble"]
    status, data = edit(
        {"action": "entry", "section": "experience", "entry": {"company": "X"}}
    )
    assert status == 400

    status, _ = edit({"action": "nope"})
    assert status == 400


def test_loading_unknown_profile_returns_404(server) -> None:
    base, _ = server
    status, _ = _request(base + "/api/chat/load", "POST", {"profile_id": "../x"})
    assert status == 404
    status, _ = _request(base + "/api/chat/load", "POST", {})
    assert status == 400


def test_chat_search_before_saving_asks_to_confirm(start_server) -> None:
    fake = make_offer_db(DB_OFFERS[:1])
    base, tmp_path = start_server(
        [
            _reply(name="search_offers", arguments={"limit": 5}),
            _reply(text="Confirm the profile first."),
        ],
        offer_db=fake,
    )

    status, data = _request(base + "/api/chat/message", "POST", {"message": "Search"})

    assert status == 200
    assert data["search"] is None
    assert fake.limits == []
    trace = sorted((tmp_path / "traces").glob("chat_*.jsonl"))[-1]
    assert "no_profile" in trace.read_text("utf-8")


def test_search_takes_a_limit(start_server) -> None:
    fake = make_offer_db(DB_OFFERS[:1])
    # The model answers without ratings, also when asked again: nothing shown.
    base, _ = start_server([_reply("Nie wiem.")] * 2, offer_db=fake)

    status, data = _request(
        base + "/api/search", "POST", {"profile_id": "jan", "limit": 30}
    )
    assert status == 200
    # The ranking picks 40 candidates whatever the limit.
    assert fake.limits == [40]
    assert data["matches"] == []
    assert data["answer"].startswith("Could not rate")

    status, data = _request(
        base + "/api/search", "POST", {"profile_id": "jan", "limit": 31}
    )
    assert status == 400


def test_reset_discards_conversation_and_draft(start_server) -> None:
    base, tmp_path = start_server(
        [
            _reply(name="save_profile_fields", arguments={"name": "Anna Nowak"}),
            _reply(text="Jaki masz adres?"),
        ]
    )
    _request(base + "/api/chat/message", "POST", {"message": "Jestem Anna."})

    status, _ = _request(base + "/api/chat/reset", "POST", {})

    assert status == 200
    _, state = _request(base + "/api/chat")
    assert state["messages"] == []
    assert state["draft"] == {}
    assert not (tmp_path / "data" / "profile_draft.json").exists()


def test_search_runs_agent_for_selected_profile(server) -> None:
    base, tmp_path = server
    status, data = _request(base + "/api/search", "POST", {"profile_id": "jan"})
    assert status == 200
    assert data["answer"] == "I found matches."
    assert data["profile"]["name"] == "Jan Example"
    assert data["matches"]
    trace_file = tmp_path / data["trace"]
    records = [json.loads(line) for line in trace_file.read_text("utf-8").splitlines()]
    assert records[0]["event"] == "model_decision"
    assert records[0]["payload"]["provider"] == "TestProvider"


def test_search_unknown_profile_returns_404(server) -> None:
    base, _ = server
    status, data = _request(base + "/api/search", "POST", {"profile_id": "../secret"})
    assert status == 404
    assert data["error"]


def test_search_without_profile_id_returns_400(server) -> None:
    base, _ = server
    status, _ = _request(base + "/api/search", "POST", {})
    assert status == 400


def test_shortlist_add_and_confirmed_remove(server) -> None:
    base, _ = server
    status, data = _request(
        base + "/api/shortlist/add",
        "POST",
        {"profile_id": "jan", "offer_id": "offer-001"},
    )
    assert status == 200
    assert data["status"] == "added"
    status, data = _request(base + "/api/shortlist?profile_id=jan")
    assert [o["id"] for o in data["offers"]] == ["offer-001"]

    status, data = _request(
        base + "/api/shortlist/remove",
        "POST",
        {"profile_id": "jan", "offer_id": "offer-001"},
    )
    assert data["status"] == "confirmation_required"
    status, data = _request(
        base + "/api/shortlist/remove",
        "POST",
        {"profile_id": "jan", "offer_id": "offer-001", "confirmed": True},
    )
    assert data["status"] == "removed"


def test_each_profile_has_its_own_shortlist(server) -> None:
    base, tmp_path = server
    other = save_profile(
        tmp_path / "data" / "profiles",
        Profile(name="Ola Druga", location="Łódź", skills=["SQL"]),
    )
    _request(
        base + "/api/shortlist/add",
        "POST",
        {"profile_id": "jan", "offer_id": "offer-002"},
    )
    _, jan_list = _request(base + "/api/shortlist?profile_id=jan")
    _, other_list = _request(base + f"/api/shortlist?profile_id={other}")
    assert [o["id"] for o in jan_list["offers"]] == ["offer-002"]
    assert other_list["offers"] == []


def test_shortlist_rejects_unknown_profile(server) -> None:
    base, _ = server
    status, _ = _request(base + "/api/shortlist?profile_id=../secret")
    assert status == 404
    status, _ = _request(
        base + "/api/shortlist/add",
        "POST",
        {"profile_id": "nie-ma", "offer_id": "offer-001"},
    )
    assert status == 404


def test_shortlist_add_unknown_offer(server) -> None:
    base, _ = server
    status, data = _request(
        base + "/api/shortlist/add",
        "POST",
        {"profile_id": "jan", "offer_id": "nope"},
    )
    assert data["status"] == "not_found"


def test_search_returns_run_steps(server) -> None:
    base, _ = server
    status, data = _request(base + "/api/search", "POST", {"profile_id": "jan"})
    assert status == 200
    kinds = [step["kind"] for step in data["steps"]]
    assert kinds == ["decision"]
    assert data["steps"][0]["provider"] == "TestProvider"


def test_search_in_offer_db_and_shortlist_its_offer(start_server) -> None:
    fake = make_offer_db(DB_OFFERS[:1])
    base, _ = start_server(
        [_rate(("o1", 8, "SQL and Excel fit."))],
        offer_db=fake,
    )

    status, data = _request(base + "/api/search", "POST", {"profile_id": "jan"})

    assert status == 200
    assert [m["id"] for m in data["matches"]] == ["justjoin:remote-analyst"]
    assert data["matches"][0]["requirements"] == "SQL, Excel"
    assert data["matches"][0]["fit"] == 8
    assert data["matches"][0]["reason"] == "SQL and Excel fit."
    assert fake.limits == [40]
    assert [s["kind"] for s in data["steps"]] == ["decision", "result"]

    status, data = _request(
        base + "/api/shortlist/add",
        "POST",
        {"profile_id": "jan", "offer_id": "justjoin:remote-analyst"},
    )
    assert data["status"] == "added"
    status, data = _request(base + "/api/shortlist?profile_id=jan")
    [saved] = data["offers"]
    assert saved["id"] == "justjoin:remote-analyst"
    assert saved["title"] == "Data Analyst"
    assert saved["company"] == "Zdalna Firma"
    assert saved["remote"] is True
    assert saved["url"] == "https://justjoin.it/job-offer/remote-analyst"
    assert "requirements" not in saved


def test_search_shows_exactly_the_top_rated_offers(start_server) -> None:
    # The ranking for jan: remote-analyst, java, bi-krakow, warehouse (o1-o4).
    base, _ = start_server(
        [
            _rate(
                ("o1", 7, "SQL pasuje."),
                ("o2", 3, "Another profession."),
                ("o3", 9, "Power BI i SQL."),
                ("o4", 0, "Magazyn."),
            )
        ],
        offer_db=make_offer_db(),
    )

    status, data = _request(
        base + "/api/search", "POST", {"profile_id": "jan", "limit": 2}
    )

    assert status == 200
    assert data["candidates"] == 4
    # Exactly the 2 asked for, best first, whatever their rating.
    assert [(m["id"], m["fit"]) for m in data["matches"]] == [
        ("justjoin:bi-krakow", 9),
        ("justjoin:remote-analyst", 7),
    ]
    for match in data["matches"]:
        assert 0 <= match["score"] <= 1
        assert match["score"] == round(match["score"], 2)


def test_search_shows_weak_offers_too_when_asked_for_more(start_server) -> None:
    base, _ = start_server(
        [
            _rate(
                ("o1", 6, "Brakuje Power BI."),
                ("o2", 2, "Wymaga 5 lat."),
                ("o3", 5, "Brakuje Excela."),
                ("o4", 0, "Magazyn."),
            )
        ],
        offer_db=make_offer_db(),
    )

    status, data = _request(
        base + "/api/search", "POST", {"profile_id": "jan", "limit": 4}
    )

    assert status == 200
    assert [m["fit"] for m in data["matches"]] == [6, 5, 2, 0]
    assert data["answer"].startswith("Rated 4 of 4 candidates")


def test_offers_left_out_of_the_answer_are_asked_about_again(start_server) -> None:
    base, _ = start_server(
        [
            _rate(("o1", 8, "SQL."), ("o2", 1, "Java.")),
            # Asked again about bi-krakow and warehouse, now o1 and o2.
            _rate(("o1", 9, "Power BI."), ("o2", 0, "Magazyn.")),
        ],
        offer_db=make_offer_db(),
    )

    status, data = _request(base + "/api/search", "POST", {"profile_id": "jan"})

    assert {m["id"]: m["fit"] for m in data["matches"]} == {
        "justjoin:remote-analyst": 8,
        "justjoin:java": 1,
        "justjoin:bi-krakow": 9,
        "justjoin:warehouse": 0,
    }


def test_cv_review_flow(start_server, monkeypatch):
    from test_cv_import import page

    from agent_project.cv_merge import merge

    monkeypatch.setattr("agent_project.cv_import.sandbox", merge)
    reply = _reply(name="propose_profile_update", arguments={"skills": ["Go", "Rust"]})
    base, _ = start_server([reply] * 3)

    def post(action, **body):
        return _request(base + "/api/cv/" + action, "POST", body)

    def preview_token():
        status, data = post("preview", image=page("CV: Go"))
        assert status == 200
        assert data["changes"] == {"skills": ["Go", "Rust"]}
        assert _request(base + "/api/chat")[1]["draft"] == {}
        return data["token"]

    token = preview_token()
    assert post("discard", token=token)[0] == 200
    assert post("apply", token=token)[0] == 409
    token = preview_token()
    _request(base + "/api/chat/reset", "POST", {})
    assert post("apply", token=token)[0] == 409
    token = preview_token()
    applied = post("apply", token=token, selected_skills=["Go"])[1]
    assert applied["draft"] == {"skills": ["Go"]}
    assert post("apply", token=token)[0] == 409
    assert len(_request(base + "/api/profiles")[1]["profiles"]) == 1
