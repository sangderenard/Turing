"""Dungeon Master observation options from authored Machine Sim controls."""


def observation_options(node):
    if node.get("kind") != "machine":
        return []
    extensions = node.get("extensions")
    record = extensions.get("machine-sim") if isinstance(extensions, dict) else None
    controls = record.get("controls") if isinstance(record, dict) else None
    if not isinstance(controls, list):
        return []
    options = []
    seen = set()
    for control in controls:
        if not isinstance(control, dict):
            continue
        identity, label, action = (control.get(key) for key in ("id", "label", "action"))
        if (not all(isinstance(value, str) and value.strip() for value in (identity, label, action))
                or identity in seen or type(control.get("drag")) is not bool
                or type(control.get("rear")) is not bool):
            continue
        seen.add(identity)
        options.append({"id": identity, "label": label, "action": action,
                        "gesture": "drag" if control["drag"] else "press", "rear": control["rear"]})
    return options
