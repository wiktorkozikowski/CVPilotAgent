import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent_project.llm import MAX_STEPS, bounded_run
from agent_project.matching import search_offers
from agent_project.models import Offer, OfferMatch, Profile
from agent_project.offer_db import LEVELS, MAX_QUERY_CHARS, OfferDB
from agent_project.shortlist import add_to_shortlist, remove_from_shortlist
from agent_project.tracing import append_trace

MAX_RUN_COST_USD = 0.10
# The model sees this much of each offer's requirements; the rest stays for CVs.
# Short, because search_offers hands it up to 100 candidates at once.
REQUIREMENTS_FOR_MODEL = 250
# Fields of a ranked offer the model gets; the link and source are left out.
OFFER_FIELDS_FOR_MODEL = {
    "id",
    "title",
    "company",
    "location",
    "remote",
    "employment_type",
    "salary_min",
    "salary_max",
    "salary_currency",
    "salary_unit",
    "requirements",
}
MAX_PICKS = 30
MAX_REASON_CHARS = 300

# Finds offers for a profile: the offer database, or the local matching.
SearchFn = Callable[[Profile, int], list[OfferMatch]]

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_offers",
            "description": (
                "Returns candidates: offers that fit the user's profile, best first "
                "by the code ranking (score). matched_skills lists the profile's "
                "skills the offer names; conflicts lists what in the offer goes "
                "against the user's preferences (level, work mode, employment "
                "type, pay). Use it when the user wants to see job offers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": (
                            "How many candidates to return, from 1 to 100. "
                            "Default 10."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_shortlist",
            "description": (
                "Adds an offer to the shortlist. Give the id of an offer from the "
                "search_offers results. Returns status: added, already_exists or "
                "not_found."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "offer_id": {
                        "type": "string",
                        "description": "Offer id from the search_offers results.",
                    }
                },
                "required": ["offer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_from_shortlist",
            "description": (
                "Removes an offer from the shortlist. Works only after the user "
                "confirms. Returns status: removed, not_found or "
                "confirmation_required."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "offer_id": {
                        "type": "string",
                        "description": "Offer id from the shortlist.",
                    }
                },
                "required": ["offer_id"],
            },
        },
    },
]

# Tools for browsing the offer database; the model gets them only when the app
# has one (OfferDB). None of them changes the database.
DB_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "browse_offers",
            "description": (
                "Searches the whole offer database by the meaning of your query "
                "(e.g. 'data analyst SQL Power BI', 'customer service in "
                "English'). Use it to find offers search_offers did not show: other "
                "job titles, related roles, specific skills. Returns short offer "
                "summaries with similarity (0-1, higher = closer to the query), "
                "years_required (years of experience from the text, if stated) and "
                "conflicts. Offers above the user's level are left out."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": f"What to look for, up to {MAX_QUERY_CHARS} "
                        "characters.",
                    },
                    "city": {
                        "type": "string",
                        "description": "Only offers in this city.",
                    },
                    "remote": {
                        "type": "boolean",
                        "description": "true: remote only; false: office only.",
                    },
                    "level": {"type": "string", "enum": list(LEVELS)},
                    "employment_type": {
                        "type": "string",
                        "enum": ["FULL_TIME", "PART_TIME", "CONTRACTOR", "INTERN"],
                    },
                    "skip_seen": {
                        "type": "boolean",
                        "description": (
                            "true: leaves out offers you have already seen in this "
                            "conversation. Default true."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": "How many offers to return, 1 to 30. "
                        "Default 10.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_offer",
            "description": (
                "Returns one offer in full: requirements, duties, link, pay and "
                "expiry date. Use it when the short summary is not enough."
            ),
            "parameters": {
                "type": "object",
                "properties": {"offer_id": {"type": "string"}},
                "required": ["offer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_with_profile",
            "description": (
                "Compares one offer with the user's profile: which of their skills "
                "the offer names and which not, whether the title fits the target "
                "roles and what goes against their preferences."
            ),
            "parameters": {
                "type": "object",
                "properties": {"offer_id": {"type": "string"}},
                "required": ["offer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "choose_offers",
            "description": (
                "Saves your choice: the offers that really fit the profile, best "
                "first, each with a short reason. The user sees only these offers. "
                "An empty list means there are no good matches. Call it once, at "
                "the end; a later call replaces the earlier one. Offers above the "
                "user's level (by title or required years of experience) are "
                "refused. Returns status ok, the saved ids (chosen), the refused "
                "ones with a reason (refused) and ids not in the database "
                "(unknown)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "offers": {
                        "type": "array",
                        "maxItems": MAX_PICKS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "offer_id": {"type": "string"},
                                "reason": {
                                    "type": "string",
                                    "description": (
                                        "What fits and what is missing, one short "
                                        "sentence."
                                    ),
                                },
                            },
                            "required": ["offer_id", "reason"],
                        },
                    }
                },
                "required": ["offers"],
            },
        },
    },
]
DB_TOOL_NAMES = {tool["function"]["name"] for tool in DB_TOOLS}

SYSTEM_PROMPT = (
    "You are an assistant that helps people find a job. Your goal is to show the "
    "user offers that fit their skills and, when they ask, to add chosen offers "
    "to their shortlist.\n"
    "Use the search_offers tool. Add to the shortlist only offers from the "
    "search_offers results, by their id. Do not invent offers, companies, links "
    "or ids. Rely only on tool results.\n"
    "If adding returns already_exists or not_found, do not repeat the same call. "
    "Choose another offer or tell the user.\n"
    "Removing from the shortlist needs the user's consent. If "
    "remove_from_shortlist returns confirmation_required, say that the offer was "
    "not removed.\n"
    "If an offer has non-empty conflicts, say next to it what does not fit the "
    "user's preferences.\n"
    "Independent tool calls may be requested together in one reply.\n"
    "When the results are ready, summarise them briefly in a few points and stop."
)

# The prompt when the model can browse the offer database: it looks around and
# makes the choice itself, so it must not stop after the first ranking.
DB_SYSTEM_PROMPT = (
    "You are an assistant that helps people find a job. From the candidates the "
    "ranking picked, you choose the offers that really fit the user's profile. "
    "The user sees only your choice.\n"
    "Work in steps:\n"
    "1. search_offers with limit 100: candidates from the whole database, best "
    "first by the ranking. The ranking looks at similarity of content, so a high "
    "score does not mean the user meets the requirements.\n"
    "2. Review the candidates. For promising ones you are unsure about, use "
    "compare_with_profile or show_offer. Request independent calls (e.g. several "
    "compare_with_profile) together in one step.\n"
    "3. Optionally browse_offers, when roles related to the target roles are "
    "missing among the candidates.\n"
    "4. choose_offers: only well-fitting offers, best first, at most as many as "
    "the user asks for, each with a short reason.\n"
    "An offer fits well when: the role matches what the user is looking for; the "
    "user has most key requirements (check matched_skills and the requirements); "
    "the level and required years of experience fit the profile; the location or "
    "remote work fits. If an offer needs many technologies the user does not "
    "know, or is for someone with more experience, do not choose it, even with a "
    "high score.\n"
    "Fewer offers are better than weak ones. If there are fewer good ones than the "
    "user asks for, choose fewer. If there are none, call choose_offers with an "
    "empty list and say that you found no good matches and why (e.g. what is "
    "missing most often).\n"
    "5. A short summary, without listing all offers, because the table shows "
    "them.\n"
    f"Do not finish before calling choose_offers. You have at most {MAX_STEPS} "
    "steps. Use only ids from tool results; do not invent offers, companies or "
    "links. Add to the shortlist (add_to_shortlist) only when the user asks. "
    "Removing from the shortlist needs the user's consent: if "
    "remove_from_shortlist returns confirmation_required, say that the offer was "
    "not removed."
)
# Sent once by the app when the model wants to finish without a choice.
PICK_REMINDER = (
    "You have not saved a choice yet. Call choose_offers now with the offers that "
    "really fit (with a reason for each), or with an empty list if there are "
    "none, then summarise briefly."
)


def system_prompt(db: OfferDB | None) -> str:
    return SYSTEM_PROMPT if db is None else DB_SYSTEM_PROMPT


def tools_for(db: OfferDB | None) -> list[dict[str, Any]]:
    return TOOLS if db is None else [*TOOLS, *DB_TOOLS]


def _deny(offer_id: str) -> bool:
    return False


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _match_for_model(match: OfferMatch) -> dict[str, Any]:
    data = match.model_dump(mode="json", exclude_none=True)
    data["offer"] = {
        key: value
        for key, value in data["offer"].items()
        if key in OFFER_FIELDS_FOR_MODEL
    }
    requirements = data["offer"].get("requirements")
    if requirements and len(requirements) > REQUIREMENTS_FOR_MODEL:
        data["offer"]["requirements"] = requirements[:REQUIREMENTS_FOR_MODEL] + " …"
    return data


def _remember(offers: list[Offer], db: OfferDB | None, offer_id: str) -> None:
    """Make an offer from the database known to the shortlist functions."""
    if db is None or any(offer.id == offer_id for offer in offers):
        return
    offer = db.offer(offer_id)
    if offer is not None:
        offers.append(offer)


def _status(status: str, **payload: Any) -> str:
    return json.dumps({"status": status, **payload}, ensure_ascii=False)


def _browse(
    arguments: dict[str, Any],
    profile: Profile | None,
    offers: list[Offer],
    db: OfferDB,
) -> str:
    query = arguments.get("query")
    limit = arguments.get("limit", 10)
    city = arguments.get("city")
    remote = arguments.get("remote")
    skip_seen = arguments.get("skip_seen", True)
    if not isinstance(query, str):
        return _error("query must be text.")
    if isinstance(limit, bool) or not isinstance(limit, int):
        return _error("limit must be an integer from 1 to 30.")
    if city is not None and not isinstance(city, str):
        return _error("city must be text.")
    if remote is not None and not isinstance(remote, bool):
        return _error("remote must be true or false.")
    if not isinstance(skip_seen, bool):
        return _error("skip_seen must be true or false.")
    try:
        found = db.browse(
            query,
            limit=limit,
            city=city or None,
            remote=remote,
            level=arguments.get("level"),
            employment_type=arguments.get("employment_type"),
            exclude={offer.id for offer in offers} if skip_seen else None,
            profile=profile,
        )
    except ValueError as error:
        return _error(str(error))
    for item in found:
        _remember(offers, db, item["id"])
    return _status("ok", offers=found)


def _pick(
    arguments: dict[str, Any],
    profile: Profile | None,
    offers: list[Offer],
    db: OfferDB,
    picks: list[dict[str, str]] | None,
) -> str:
    """Save the model's choice. Offers above the user's level (by the site's
    tag, the title or the years they ask for) are refused, so the table never
    shows them."""
    items = arguments.get("offers")
    if not isinstance(items, list) or len(items) > MAX_PICKS:
        return _error(f"offers must be a list of up to {MAX_PICKS} items.")
    chosen: list[dict[str, str]] = []
    unknown: list[str] = []
    refused: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            return _error("Each item is an object with offer_id and reason.")
        offer_id, reason = item.get("offer_id"), item.get("reason")
        if not isinstance(offer_id, str) or not isinstance(reason, str):
            return _error("offer_id and reason must be text.")
        problems = db.level_problems(profile, offer_id) if profile else []
        if db.get(offer_id) is None:
            unknown.append(offer_id)
        elif problems:
            refused.append({"offer_id": offer_id, "reasons": problems})
        elif all(pick["offer_id"] != offer_id for pick in chosen):
            chosen.append({"offer_id": offer_id, "reason": reason[:MAX_REASON_CHARS]})
            _remember(offers, db, offer_id)
    if picks is not None:
        picks[:] = chosen
    return _status(
        "ok",
        chosen=[pick["offer_id"] for pick in chosen],
        unknown=unknown,
        refused=refused,
    )


def _run_db_tool(
    name: str,
    arguments: dict[str, Any],
    profile: Profile | None,
    offers: list[Offer],
    db: OfferDB,
    picks: list[dict[str, str]] | None,
) -> str:
    if name == "browse_offers":
        return _browse(arguments, profile, offers, db)
    if name == "choose_offers":
        return _pick(arguments, profile, offers, db, picks)

    offer_id = arguments.get("offer_id")
    if not isinstance(offer_id, str) or not offer_id:
        return _error("offer_id must be non-empty text.")
    if name == "show_offer":
        result = db.details(offer_id)
    elif profile is None:
        return _status("no_profile", message="The profile is not saved.")
    else:
        result = db.compare(profile, offer_id)
    if result is None:
        return _status("not_found", offer_id=offer_id)
    _remember(offers, db, offer_id)
    return _status("ok", offer=result)


def run_tool(
    call: dict,
    profile: Profile,
    offers: list[Offer],
    shortlist_path: Path,
    confirm: Callable[[str], bool] = _deny,
    search: SearchFn | None = None,
    db: OfferDB | None = None,
    picks: list[dict[str, str]] | None = None,
) -> str:
    """Check one model request in Python, then run the matching function.

    Offers the model sees (from `search` or `db`) are appended to `offers`, so a
    later add_to_shortlist can find them. choose_offers fills `picks`.
    """
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return _error("The tool arguments are not valid JSON.")
    if not isinstance(arguments, dict):
        return _error("The tool arguments must be a JSON object.")

    if call["name"] == "search_offers":
        limit = arguments.get("limit", 10)
        if isinstance(limit, bool) or not isinstance(limit, int):
            return _error("limit must be an integer from 1 to 100.")
        try:
            if search is not None:
                matches = search(profile, limit)
            elif db is not None:
                matches = db.match_profile(profile, limit)
            else:
                matches = search_offers(profile, offers, limit=limit)
        except ValueError as error:
            return _error(str(error))
        known = {offer.id for offer in offers}
        offers.extend(m.offer for m in matches if m.offer.id not in known)
        return json.dumps(
            {"status": "ok", "offers": [_match_for_model(m) for m in matches]},
            ensure_ascii=False,
        )

    if db is not None and call["name"] in DB_TOOL_NAMES:
        return _run_db_tool(call["name"], arguments, profile, offers, db, picks)

    if call["name"] == "add_to_shortlist":
        offer_id = arguments.get("offer_id")
        if not isinstance(offer_id, str) or not offer_id:
            return _error("offer_id must be non-empty text.")
        _remember(offers, db, offer_id)
        result = add_to_shortlist(offer_id, offers, shortlist_path)
        return result.model_dump_json()

    if call["name"] == "remove_from_shortlist":
        offer_id = arguments.get("offer_id")
        if not isinstance(offer_id, str) or not offer_id:
            return _error("offer_id must be non-empty text.")
        # Confirmation comes from the application (e.g. a user prompt), never from
        # the model's arguments, so a "confirmed" field from the model is ignored.
        confirmed = confirm(offer_id)
        result = remove_from_shortlist(offer_id, shortlist_path, confirmed=confirmed)
        return result.model_dump_json()

    return _error(f"Unknown tool: {call['name']}")


@bounded_run
def run_agent(
    client,
    messages,
    profile,
    offers,
    trace_path: Path,
    max_steps: int = MAX_STEPS,
    shortlist_path: Path = Path("data/shortlist.json"),
    confirm: Callable[[str], bool] = _deny,
    max_cost_usd: float = MAX_RUN_COST_USD,
    tools: list[dict[str, Any]] | None = None,
    dispatch: Callable[[dict], str] | None = None,
    search: SearchFn | None = None,
    db: OfferDB | None = None,
    picks: list[dict[str, str]] | None = None,
) -> str:
    """Run the model loop. `tools` and `dispatch` let other flows reuse this loop.

    With `db` the model also gets the tools that browse the offer database.
    With `picks` as well, a model that wants to finish before choose_offers is
    reminded once (the reminder costs one of the `max_steps`). All tool calls of
    one reply run in that step, in order.
    """
    active_tools = tools_for(db) if tools is None else tools
    remind = db is not None and picks is not None and tools is None
    picked = False
    spent_usd = 0.0
    max_steps = min(max_steps, MAX_STEPS)
    for step in range(1, max_steps + 1):
        reply = client.complete(messages, active_tools)
        spent_usd += reply["usage"].get("cost") or 0.0
        append_trace(
            trace_path,
            "model_decision",
            {
                "step": step,
                "provider": reply.get("provider"),
                "model": reply.get("model"),
                "text": reply["text"],
                "tool_calls": reply["tool_calls"],
                "usage": reply["usage"],
                "latency_ms": reply["latency_ms"],
                "run_cost_usd": spent_usd,
            },
        )

        if spent_usd > max_cost_usd:
            append_trace(
                trace_path,
                "cost_limit",
                {"step": step, "spent_usd": spent_usd, "limit_usd": max_cost_usd},
            )
            raise RuntimeError(
                f"Run cost limit exceeded: {spent_usd:.6g} USD "
                f"of {max_cost_usd:.6g} USD"
            )

        if not reply["tool_calls"]:
            if remind and not picked and step < max_steps:
                remind = False
                messages.append({"role": "assistant", "content": reply["text"] or ""})
                messages.append({"role": "user", "content": PICK_REMINDER})
                append_trace(
                    trace_path, "reminder", {"step": step, "text": PICK_REMINDER}
                )
                continue
            return reply["text"]

        calls = reply["tool_calls"]
        picked = picked or any(call["name"] == "choose_offers" for call in calls)
        messages.append(
            {
                "role": "assistant",
                "content": reply["text"] or "",
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"],
                        },
                    }
                    for call in calls
                ],
            }
        )

        for call in calls:
            if dispatch is None:
                result = run_tool(
                    call,
                    profile,
                    offers,
                    shortlist_path,
                    confirm,
                    search=search,
                    db=db,
                    picks=picks,
                )
            else:
                result = dispatch(call)
            append_trace(
                trace_path,
                "tool_result",
                {"step": step, "tool": call["name"], "result": result},
            )
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )

    append_trace(trace_path, "step_limit", {"max_steps": max_steps})
    raise RuntimeError(f"Step limit reached ({max_steps} model steps)")
