"""Pure merge worker. Runs inside a disposable container with JSON on stdin."""

import json
import sys


def merge(base, fields):
    changes, conflicts = {}, {}
    for key, value in fields.items():
        old = base.get(key)
        if isinstance(value, list):
            combined = list(old or [])
            for entry in value:
                if entry in combined:
                    continue
                if key == "skills" and entry.casefold() in [
                    skill.casefold() for skill in combined
                ]:
                    continue
                if key == "languages" and any(
                    x["name"].casefold() == entry["name"].casefold() for x in combined
                ):
                    conflicts[key] = value
                    continue
                combined.append(entry)
            if combined != (old or []):
                changes[key] = combined
        elif old and old != value:
            conflicts[key] = value
        elif not old:
            changes[key] = value
    return {"changes": changes, "conflicts": conflicts}


if __name__ == "__main__":
    print(json.dumps(merge(*json.load(sys.stdin))))
