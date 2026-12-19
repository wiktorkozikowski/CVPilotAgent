"""Builds a user profile in a chat: a draft file, typed tools, and their checks.

The model may request a tool call. Every check happens here in Python:
arguments are validated against ProfileDraft, the save needs a confirmation that
comes from the application (never from the model's arguments), and nothing is
saved while required fields are missing.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_project.agent import MAX_RUN_COST_USD, MAX_STEPS, _error, run_agent
from agent_project.models import (
    EMAIL_PATTERN,
    MAX_SUMMARY_CHARS,
    PHONE_PATTERN,
    Certificate,
    Currency,
    DrivingLicense,
    Education,
    EmploymentType,
    Experience,
    Language,
    LanguageLevel,
    Profile,
    Project,
    SalaryExpectation,
    SalaryUnit,
    Seniority,
    Url,
    WorkMode,
    languages_from_names,
)
from agent_project.profiles import save_profile

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DRAFT_PATH = DATA_DIR / "profile_draft.json"
PROFILES_DIR = DATA_DIR / "profiles"
REQUIRED_FIELDS = ("name", "location", "target_roles", "skills")

# Limits: a full CV can hold many roles and skills, but a single chat turn
# should add only a few at a time.
MAX_ROLES = 100
MAX_SKILLS = 200
MAX_LANGUAGES = 20
MAX_ENTRIES = 30
MAX_ITEMS_PER_CALL = 20

LIST_SECTIONS = ("target_roles", "skills")
ENTRY_MODELS: dict[str, type[BaseModel]] = {
    "languages": Language,
    "experience": Experience,
    "education": Education,
    "projects": Project,
    "certificates": Certificate,
}


class ProfileDraft(BaseModel):
    """A profile that may still be incomplete. Unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=120)
    location: str | None = Field(default=None, max_length=120)
    email: str | None = Field(default=None, max_length=254, pattern=EMAIL_PATTERN)
    phone: str | None = Field(default=None, pattern=PHONE_PATTERN)
    linkedin: Url | None = None
    github: Url | None = None
    website: Url | None = None
    summary: str | None = Field(default=None, max_length=MAX_SUMMARY_CHARS)
    target_roles: list[str] | None = Field(default=None, max_length=MAX_ROLES)
    seniority: list[Seniority] | None = Field(default=None, max_length=5)
    work_modes: list[WorkMode] | None = Field(default=None, max_length=3)
    employment_types: list[EmploymentType] | None = Field(default=None, max_length=4)
    salary_expectation: SalaryExpectation | None = None
    skills: list[str] | None = Field(default=None, max_length=MAX_SKILLS)
    languages: list[Language] | None = Field(default=None, max_length=MAX_LANGUAGES)
    experience: list[Experience] | None = Field(default=None, max_length=MAX_ENTRIES)
    education: list[Education] | None = Field(default=None, max_length=MAX_ENTRIES)
    projects: list[Project] | None = Field(default=None, max_length=MAX_ENTRIES)
    certificates: list[Certificate] | None = Field(default=None, max_length=MAX_ENTRIES)
    driving_licenses: list[DrivingLicense] | None = Field(default=None, max_length=16)

    _old_languages = field_validator("languages", mode="before")(languages_from_names)

    @field_validator("name", "location", "summary")
    @classmethod
    def _not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("target_roles", "skills")
    @classmethod
    def _items_not_blank(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        items = [item.strip() for item in value]
        if any(not item for item in items):
            raise ValueError("items must not be blank")
        return items


def _load_draft(draft_path: Path) -> dict[str, Any]:
    if not draft_path.exists():
        return {}
    return json.loads(draft_path.read_text(encoding="utf-8"))


def _save_draft(draft_path: Path, draft: dict[str, Any]) -> None:
    draft_path.parent.mkdir(parents=True, exist_ok=True)
    draft_path.write_text(
        json.dumps(draft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_profile_into_draft(profile: Profile, draft_path: Path) -> dict[str, Any]:
    """Replace the draft with a saved profile, so the chat can edit it."""
    _save_draft(draft_path, profile.model_dump(mode="json", exclude_none=True))
    return get_draft(draft_path)


def missing_fields(draft: dict[str, Any]) -> list[str]:
    return [field for field in REQUIRED_FIELDS if not draft.get(field)]


def get_draft(draft_path: Path) -> dict[str, Any]:
    """Read-only: the draft so far and the required fields still missing."""
    draft = _load_draft(draft_path)
    return {"status": "ok", "draft": draft, "missing_fields": missing_fields(draft)}


def update_draft(fields: dict[str, Any], draft_path: Path) -> dict[str, Any]:
    """Reversible write: merge validated fields into the draft.

    Nothing is written when any field is invalid, so a bad value never
    overwrites a good one. A list passed here replaces the previous list.
    """
    unknown = sorted(set(fields) - set(ProfileDraft.model_fields))
    if unknown:
        return {
            "status": "validation_error",
            "message": f"Unknown fields: {', '.join(unknown)}",
        }

    merged = {**_load_draft(draft_path), **fields}
    try:
        validated = ProfileDraft.model_validate(merged)
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        return {
            "status": "validation_error",
            "message": f"Invalid value of field {location}: {first['msg']}",
        }

    draft = validated.model_dump(exclude_none=True)
    _save_draft(draft_path, draft)
    return {"status": "ok", "draft": draft, "missing_fields": missing_fields(draft)}


def _merge_unique(existing: list[str], new: list[str]) -> list[str]:
    """Append items, skipping any already present (case-insensitive)."""
    seen = {item.casefold() for item in existing}
    merged = list(existing)
    for item in new:
        key = item.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            merged.append(item.strip())
    return merged


def add_items(section: Any, items: Any, draft_path: Path) -> dict[str, Any]:
    """Append roles or skills to the draft without resending the whole list."""
    if section not in LIST_SECTIONS:
        return _validation_error(f"Unknown section: {section}")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS_PER_CALL:
        return _validation_error(f"Give 1 to {MAX_ITEMS_PER_CALL} items.")
    if not all(isinstance(item, str) for item in items):
        return _validation_error("Items must be text.")

    current = _load_draft(draft_path).get(section, [])
    return update_draft({section: _merge_unique(current, items)}, draft_path)


def add_entry(section: str, entry: dict[str, Any], draft_path: Path) -> dict[str, Any]:
    """Append one entry (a job, a school, a language...), checked against its model.

    A language already in the draft is replaced, so its level can be corrected.
    """
    try:
        validated = ENTRY_MODELS[section].model_validate(entry)
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        return _validation_error(f"Invalid value of field {location}: {first['msg']}")

    current = _load_draft(draft_path).get(section, [])
    if section == "languages":
        name = validated.name.casefold()
        current = [
            item
            for item in languages_from_names(current)
            if str(item.get("name", "")).casefold() != name
        ]
    if len(current) >= MAX_ENTRIES:
        return _validation_error(f"At most {MAX_ENTRIES} entries can be saved.")
    entries = [*current, validated.model_dump(exclude_none=True)]
    return update_draft({section: entries}, draft_path)


def _bad_index(index: Any, items: list) -> bool:
    return (
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < len(items)
    )


def replace_item(
    section: Any, index: Any, value: Any, draft_path: Path
) -> dict[str, Any]:
    """Correct one role or skill in place. Used by the page, not the model."""
    if section not in LIST_SECTIONS:
        return _validation_error(f"Unknown section: {section}")
    if not isinstance(value, str) or not value.strip():
        return _validation_error("The item must not be blank.")
    items = list(_load_draft(draft_path).get(section, []))
    if _bad_index(index, items):
        return {"status": "not_found"}
    value = value.strip()
    if any(
        other.casefold() == value.casefold()
        for position, other in enumerate(items)
        if position != index
    ):
        return _validation_error("This item is already on the list.")
    items[index] = value
    return update_draft({section: items}, draft_path)


def save_entry(
    section: Any, entry: Any, draft_path: Path, index: Any = None
) -> dict[str, Any]:
    """Add an entry, or with `index` replace that one. Used by the page."""
    if section not in ENTRY_MODELS:
        return _validation_error(f"Unknown section: {section}")
    if not isinstance(entry, dict):
        return _validation_error("The entry must be a JSON object.")
    if index is None:
        return add_entry(section, entry, draft_path)
    try:
        validated = ENTRY_MODELS[section].model_validate(entry)
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        return _validation_error(f"Invalid value of field {location}: {first['msg']}")

    current = list(_load_draft(draft_path).get(section, []))
    if section == "languages":
        current = languages_from_names(current)
    if _bad_index(index, current):
        return {"status": "not_found"}
    if section == "languages" and any(
        str(item.get("name", "")).casefold() == validated.name.casefold()
        for position, item in enumerate(current)
        if position != index
    ):
        return _validation_error("This language is already on the list.")
    current[index] = validated.model_dump(exclude_none=True)
    return update_draft({section: current}, draft_path)


def remove_item(section: str, index: int, draft_path: Path) -> dict[str, Any]:
    """Remove one item by its position (0-based). Used by the page, not the model."""
    if section not in (*LIST_SECTIONS, *ENTRY_MODELS):
        return _validation_error(f"Unknown section: {section}")
    draft = _load_draft(draft_path)
    items = draft.get(section, [])
    if _bad_index(index, items):
        return {"status": "not_found"}
    del items[index]
    _save_draft(draft_path, draft)
    return {
        "status": "removed",
        "draft": draft,
        "missing_fields": missing_fields(draft),
    }


def finalize_profile(
    draft_path: Path,
    profiles_dir: Path,
    confirmed: bool,
    profile_id: str | None = None,
    keep_draft: bool = False,
) -> dict[str, Any]:
    """Sensitive: save the draft as a profile, only after the user confirmed.

    `confirmed` must come from the application, never from the model's arguments.
    With `profile_id` the draft overwrites that saved profile instead of adding a
    new one; with `keep_draft` the draft stays, so the chat can go on editing it.
    """
    draft = _load_draft(draft_path)
    missing = missing_fields(draft)
    if missing:
        return {"status": "incomplete", "missing_fields": missing}
    if not confirmed:
        return {"status": "confirmation_required"}

    profile = Profile.model_validate(draft)
    profile_id = save_profile(profiles_dir, profile, profile_id)
    if not keep_draft:
        draft_path.unlink(missing_ok=True)
    return {"status": "saved", "profile_id": profile_id}


def _validation_error(message: str) -> dict[str, Any]:
    return {"status": "validation_error", "message": message}


_STRING_LIST = {"type": "array", "items": {"type": "string"}}


def _enum_list(literal: Any, description: str) -> dict[str, Any]:
    """A JSON-schema list whose allowed values come from the model's Literal."""
    return {
        "type": "array",
        "items": {"type": "string", "enum": list(get_args(literal))},
        "description": description,
    }


PROFILE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_profile",
            "description": (
                "Returns the profile collected in the conversation and the list of "
                "missing required fields (missing_fields). Use it before asking "
                "for the next piece of information."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_profile_fields",
            "description": (
                "Saves contact data, the summary and job preferences the user gave. "
                "Pass only fields the user actually gave. Lists replace the earlier "
                "values. Returns status: ok or validation_error."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Full name."},
                    "location": {"type": "string", "description": "City."},
                    "email": {"type": "string", "description": "E-mail address."},
                    "phone": {"type": "string", "description": "Phone number."},
                    "linkedin": {
                        "type": "string",
                        "description": "Full LinkedIn profile URL (https://...).",
                    },
                    "github": {
                        "type": "string",
                        "description": "Full GitHub profile URL (https://...).",
                    },
                    "website": {
                        "type": "string",
                        "description": "Portfolio or website URL (https://...).",
                    },
                    "summary": {
                        "type": "string",
                        "maxLength": MAX_SUMMARY_CHARS,
                        "description": (
                            "Professional summary: 2-4 sentences on who the user is "
                            "professionally and what they are looking for."
                        ),
                    },
                    "seniority": _enum_list(
                        Seniority,
                        "Level of the jobs they look for: intern, junior, mid, "
                        "senior, lead.",
                    ),
                    "work_modes": _enum_list(
                        WorkMode,
                        "Accepted work mode: onsite, hybrid, remote.",
                    ),
                    "employment_types": _enum_list(
                        EmploymentType,
                        "Accepted employment: FULL_TIME, PART_TIME, CONTRACTOR "
                        "(B2B, contract), INTERN (internship).",
                    ),
                    "salary_expectation": {
                        "type": "object",
                        "description": "The lowest pay they accept.",
                        "properties": {
                            "min": {"type": "number", "description": "Amount."},
                            "currency": {
                                "type": "string",
                                "enum": list(get_args(Currency)),
                                "description": "Currency, PLN by default.",
                            },
                            "unit": {
                                "type": "string",
                                "enum": list(get_args(SalaryUnit)),
                                "description": "Per what: MONTH by default.",
                            },
                        },
                        "required": ["min"],
                    },
                    "driving_licenses": _enum_list(
                        DrivingLicense, "Driving licence categories, e.g. B."
                    ),
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_profile_items",
            "description": (
                "Appends target roles (target_roles) or skills (skills) to the "
                "profile. Keeps the earlier items and skips duplicates. Returns "
                "status: ok or validation_error."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": list(LIST_SECTIONS),
                        "description": "Which list.",
                    },
                    "items": {
                        **_STRING_LIST,
                        "maxItems": MAX_ITEMS_PER_CALL,
                        "description": "New items, one per element.",
                    },
                },
                "required": ["section", "items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_experience",
            "description": (
                "Adds one job to the work experience. The description is short "
                "bullet points: what the user did there. Dates as YYYY or YYYY-MM; "
                "the end is 'present' if the user still works there."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "Company."},
                    "position": {"type": "string", "description": "Job title."},
                    "start": {"type": "string", "description": "Start, YYYY-MM."},
                    "end": {
                        "type": "string",
                        "description": "End, YYYY-MM or present.",
                    },
                    "description": {
                        **_STRING_LIST,
                        "maxItems": 15,
                        "description": "What they did there, one point each.",
                    },
                },
                "required": ["company", "position", "start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_education",
            "description": (
                "Adds one school or field of study. Dates as YYYY; the end is "
                "'present' if the user still studies there."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "institution": {"type": "string", "description": "School."},
                    "degree": {
                        "type": "string",
                        "description": "Field and degree, e.g. Computer Science "
                        "(BSc).",
                    },
                    "start": {"type": "string", "description": "Start year."},
                    "end": {
                        "type": "string",
                        "description": "Graduation year or present.",
                    },
                },
                "required": ["institution", "degree"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_language",
            "description": (
                "Adds one language with its level. Adding the same language again "
                "changes its level. Do not guess the level: if the user did not "
                "give it, leave out the level field."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Language, e.g. "
                    "English."},
                    "level": {
                        "type": "string",
                        "enum": list(get_args(LanguageLevel)),
                        "description": "CEFR level or native.",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_project",
            "description": (
                "Adds one own, study or open-source project. Important especially "
                "when the user has little work experience."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Project name."},
                    "description": {
                        **_STRING_LIST,
                        "maxItems": 10,
                        "description": "What they did and with what result, one "
                        "point each.",
                    },
                    "technologies": {
                        **_STRING_LIST,
                        "maxItems": 30,
                        "description": "Technologies and tools used.",
                    },
                    "url": {
                        "type": "string",
                        "description": "Project URL (https://...).",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_certificate",
            "description": (
                "Adds one certificate, course or professional permit (e.g. AWS "
                "Cloud Practitioner, a forklift licence, a food-handling "
                "certificate). Save driving licences with save_profile_fields."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Name."},
                    "issuer": {"type": "string", "description": "Issued by."},
                    "year": {"type": "string", "description": "Year, YYYY."},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_profile",
            "description": (
                "Saves the profile after the user agreed to the summary. Works only "
                "when no required field is missing. Returns status: saved, "
                "incomplete or confirmation_required."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

PROFILE_SYSTEM_PROMPT = (
    "You are an assistant that helps the user prepare a profile (CV) for a job "
    "search. Answer in the language the user writes in.\n"
    "Keep answers short: at most three sentences and one question. Do not write "
    "long lists or suggestions of skills.\n"
    "Ask about one thing at a time, in this order: the fields in missing_fields; "
    "work experience; education; languages with level; what they look for "
    "(level, work mode, employment type, expected pay); projects; certificates, "
    "permits and driving licence; e-mail, phone and links; a short summary. "
    "Everything outside missing_fields is optional: ask once and move on if the "
    "user does not want to answer. Save only what the user gave and do not "
    "invent values.\n"
    "For experience and projects, ask for specifics: what the user did, with "
    "what, and with what result (ideally with a number). If they have little "
    "experience, ask about projects.\n"
    "Do not ask for date of birth, marital status, a photo or a full address, "
    "and do not save them: a CV does not need them.\n"
    "Append roles and skills with add_profile_items. Save a job with "
    "add_experience, a school with add_education, a language with add_language, "
    "a project with add_project, a certificate or permit with add_certificate. "
    "Save the other fields with save_profile_fields.\n"
    "If a tool returns validation_error, ask the user for a correct value.\n"
    "Before you save anything, check that the answer makes sense for the field "
    "you asked about:\n"
    "- City: if it is not the name of a place (e.g. 'pizza', 'asdf'), save "
    "nothing; say you do not know such a city and ask for another. If it looks "
    "like a typo or lacks diacritics (e.g. 'gdanks', 'krakow'), save nothing; ask "
    "'Did you mean Gdańsk?' and save the correct name only after the user "
    "confirms.\n"
    "- Roles, skills and languages: fix obvious typos the same way, asking first "
    "(e.g. 'pyton' -> 'Did you mean Python?'). If something is neither a skill "
    "nor a role, ask instead of saving.\n"
    "- Full name: if the entry does not look like a first and last name (digits, "
    "random characters, one word), ask.\n"
    "- When you ask 'Did you mean...?', do not call any tool for that field in "
    "that reply. Wait for the user to confirm, and only then save the corrected "
    "value.\n"
    "- Save names with their correct spelling, diacritics and a capital letter "
    "(e.g. 'Gdańsk', 'Anna Nowak').\n"
    "Do not reject values only because they are unusual: foreign cities, rare "
    "roles and new technologies are fine. Ask only when you are in doubt.\n"
    "When the required fields are filled in, say that the profile is shown on "
    "the left and will be saved after clicking the 'Confirm profile' button. Do "
    "not call confirm_profile yourself."
)

# Added to the chat only when the app can search offers (see run_profile_agent).
CHAT_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_offers",
        "description": (
            "Searches job offers for the user's saved profile. The results appear "
            "in the table on the right side of the page. Returns status: ok (with "
            "a list of offers), no_profile (the profile is not saved yet) or error."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 30,
                    "description": "How many offers to find, 1 to 30.",
                }
            },
            "required": ["limit"],
        },
    },
}

CHAT_SEARCH_PROMPT = (
    "\nOffer search: when the user wants to see offers (e.g. 'search offers') "
    "but did not say how many, ask for a number from 1 to 30. Then call "
    "search_offers with that number. If the tool returns no_profile, say that "
    "they first need to click 'Confirm profile'. After the search, say briefly "
    "that the offers are in the table on the right, and name at most the three "
    "best (title and company). If any has non-empty conflicts, say what does not "
    "fit. Do not invent offers."
)

# Added when the chat can also browse the offer database itself.
CHAT_DB_PROMPT = (
    "\nBrowsing the offer database: for questions about specific offers, "
    "companies, cities, technologies or related roles, use browse_offers with "
    "your own query and filters. show_offer gives the details of one offer, and "
    "compare_with_profile its fit with the saved profile. Mention only offers "
    "from tool results, with title, company and id."
)


ENTRY_TOOLS = {
    "add_experience": "experience",
    "add_education": "education",
    "add_language": "languages",
    "add_project": "projects",
    "add_certificate": "certificates",
}


def _deny() -> bool:
    return False


def run_profile_tool(
    call: dict,
    draft_path: Path = DRAFT_PATH,
    profiles_dir: Path = PROFILES_DIR,
    confirm: Callable[[], bool] = _deny,
) -> str:
    """Check one model request in Python, then run the matching function."""
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return _error("The tool arguments are not valid JSON.")
    if not isinstance(arguments, dict):
        return _error("The tool arguments must be a JSON object.")

    if call["name"] == "get_profile":
        result = get_draft(draft_path)
    elif call["name"] == "save_profile_fields":
        result = update_draft(arguments, draft_path)
    elif call["name"] == "add_profile_items":
        result = add_items(arguments.get("section"), arguments.get("items"), draft_path)
    elif call["name"] in ENTRY_TOOLS:
        result = add_entry(ENTRY_TOOLS[call["name"]], arguments, draft_path)
    elif call["name"] == "confirm_profile":
        # Arguments from the model are ignored; only the app's confirm() counts.
        result = finalize_profile(draft_path, profiles_dir, confirmed=confirm())
    else:
        return _error(f"Unknown tool: {call['name']}")
    return json.dumps(result, ensure_ascii=False)


def run_profile_agent(
    client,
    messages: list[dict],
    trace_path: Path,
    draft_path: Path = DRAFT_PATH,
    profiles_dir: Path = PROFILES_DIR,
    confirm: Callable[[], bool] = _deny,
    max_steps: int = MAX_STEPS,
    max_cost_usd: float = MAX_RUN_COST_USD,
    search: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    extra_tools: list[dict[str, Any]] | None = None,
    extra_dispatch: Callable[[dict], str] | None = None,
) -> str:
    """Run the chat that builds a profile, using the shared agent loop.

    With `search` the model also gets search_offers; `search` receives the tool's
    arguments and returns the result the model sees. `extra_tools` (e.g. the
    offer database tools) are run by `extra_dispatch`.
    """
    tools = PROFILE_TOOLS if search is None else [*PROFILE_TOOLS, CHAT_SEARCH_TOOL]
    extra_names = {tool["function"]["name"] for tool in extra_tools or []}
    if extra_tools and extra_dispatch is not None:
        tools = [*tools, *extra_tools]

    def dispatch(call: dict) -> str:
        if extra_dispatch is not None and call["name"] in extra_names:
            return extra_dispatch(call)
        if search is not None and call["name"] == "search_offers":
            try:
                arguments = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                return _error("The tool arguments are not valid JSON.")
            if not isinstance(arguments, dict):
                return _error("The tool arguments must be a JSON object.")
            return json.dumps(search(arguments), ensure_ascii=False)
        return run_profile_tool(call, draft_path, profiles_dir, confirm)

    return run_agent(
        client,
        messages,
        profile=None,
        offers=None,
        trace_path=trace_path,
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        tools=tools,
        dispatch=dispatch,
    )
