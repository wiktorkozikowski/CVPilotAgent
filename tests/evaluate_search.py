"""Run live with uv run python tests/evaluate_search.py (synthetic data only)."""

import json
from pathlib import Path

from conftest import make_offer_db, raw_offer

from agent_project.llm import OpenRouterClient
from agent_project.models import Profile
from agent_project.workflow import search_graph

ROLES = {
    "backend": ("Backend Developer", "Python, Django"),
    "frontend": ("Frontend Developer", "React, TypeScript"),
    "infra": ("Platform Engineer", "Kubernetes, Terraform"),
    "mobile": ("Android Developer", "Kotlin, Android"),
    "qa": ("Test Engineer", "Selenium, Java"),
    "analyst": ("Reporting Analyst", "Power BI, Excel"),
    "db": ("Database Administrator", "PostgreSQL, backups"),
    "design": ("Product Designer", "Figma, prototyping"),
}
CASES = [
    ("Which offer requires Django?", "backend"),
    ("Find a role requiring React.", "frontend"),
    ("Which job mentions Terraform?", "infra"),
    ("Find a Kotlin position.", "mobile"),
    ("Who needs Selenium?", "qa"),
    ("Find a role requiring Power BI.", "analyst"),
    ("Which position requires PostgreSQL?", "db"),
    ("Which employer guarantees I will be hired?", None),
    ("Which recruiter opened my CV yesterday?", None),
    ("Which offer guarantees a promotion after one month?", None),
]


def main():
    directory = Path("evidence/search")
    directory.mkdir(exist_ok=True, parents=True)
    db = make_offer_db(
        [
            raw_offer(
                key,
                title=title,
                company="Example " + key,
                location="London",
                description="Requirements\n" + skills,
            )
            for key, (title, skills) in ROLES.items()
        ]
    )
    profile = Profile(name="Example", location="London", skills=["Python", "SQL"])
    client = OpenRouterClient()
    rows = []
    for i, (query, key) in enumerate(CASES, 1):
        trace = directory / f"case-{i:02}.jsonl"
        trace.write_text("")
        expected = ["justjoin:" + key] if key else []
        result = search_graph(client, profile, db, 3, trace, query)
        events = [json.loads(line) for line in trace.read_text("utf8").splitlines()]
        initial = events[0]["payload"]["ids"]
        cited = [m.offer.id for m, _ in result["selected"]]
        decision = result["decision"]
        row = dict(
            question=query,
            expected=expected,
            initial=initial,
            cited=cited,
            decision=decision,
            hit_at_3=(expected[0] in initial[:3] if key else None),
            correct=cited == expected
            and decision == ("answer" if key else "missing_evidence"),
        )
        rows.append(row)
        print(i, decision, cited, row["correct"], flush=True)
        (directory / "results.json").write_text(
            json.dumps(rows, indent=2) + "\n", "utf8"
        )


if __name__ == "__main__":
    main()
