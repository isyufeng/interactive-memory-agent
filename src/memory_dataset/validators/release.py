"""Step 12 checks: the published episode must expose exactly the whitelisted fields.

The whitelist is `specs/benchmark_protocol.md` §2.1. Making it an exact key-set
equality is deliberate: a new field added upstream is a build failure rather than a
silent leak into what the agent sees.
"""

from typing import Any, Dict, List

# specs/benchmark_protocol.md §2.1
EPISODE_PUBLIC_KEYS = {"item_id", "language", "user_id", "sessions", "images"}
SESSION_PUBLIC_KEYS = {"session_id", "date", "turns"}
TURN_PUBLIC_KEYS = {"turn_id", "speaker", "text", "image_ids"}


def _check_keys(actual: Any, allowed: set, where: str, errors: List[str]) -> None:
    if not isinstance(actual, dict):
        errors.append(f"{where}: expected an object, got {type(actual).__name__}")
        return
    extra = sorted(set(actual) - allowed)
    missing = sorted(allowed - set(actual))
    if extra:
        errors.append(f"{where}: leaks non-public fields {extra}")
    if missing:
        errors.append(f"{where}: missing required public fields {missing}")


def validate_public_episode(episode: Dict[str, Any], where: str) -> List[str]:
    """Return every whitelist violation in one published episode."""
    errors: List[str] = []
    _check_keys(episode, EPISODE_PUBLIC_KEYS, where, errors)
    for session in episode.get("sessions", []) or []:
        session_where = f"{where}.session[{session.get('session_id', '?')}]"
        _check_keys(session, SESSION_PUBLIC_KEYS, session_where, errors)
        for turn in session.get("turns", []) or []:
            _check_keys(turn, TURN_PUBLIC_KEYS, f"{session_where}.{turn.get('turn_id', '?')}", errors)
    return errors


def validate_release_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a whole family release: public episodes plus the scoring manifest."""
    errors: List[str] = []
    for name, episode in sorted(bundle["public"].items()):
        errors.extend(validate_public_episode(episode, f"public/{name}"))

    manifest = bundle["manifest"]
    # Every published file must resolve to exactly one item, including the full episode:
    # it shares an episode_id with the base variant, so a naive hash would collide.
    published_ids = [row["item_id"] for row in manifest["items"]]
    published_ids.append(manifest["full_episode"]["item_id"])
    duplicates = sorted({i for i in published_ids if published_ids.count(i) > 1})
    if duplicates:
        errors.append(f"release_manifest: item_id collision {duplicates}")
    if manifest["full_episode"]["item_id"] != bundle["public"]["episode.json"]["item_id"]:
        errors.append("release_manifest: full_episode item_id disagrees with the published file")
    for row in manifest["items"]:
        published = bundle["public"].get(row["public_file"])
        if published is None:
            errors.append(f"release_manifest: {row['public_file']} is not published")
        elif published.get("item_id") != row["item_id"]:
            errors.append(
                f"release_manifest: {row['public_file']} carries item_id "
                f"{published.get('item_id')} but the manifest says {row['item_id']}"
            )
        if row["variant_id"] not in bundle["hidden"]:
            errors.append(f"release_manifest: no hidden bundle for variant {row['variant_id']}")

    # The whole point of the split: nothing that names an expected act may sit in public.
    for name, episode in sorted(bundle["public"].items()):
        blob = repr(episode)
        for banned in ("expected_act", "session_purpose", "counterfactual", "persona"):
            if banned in blob:
                errors.append(f"public/{name}: '{banned}' appears in the published payload")

    return {"passed": not errors, "errors": errors, "checks": [
        "episode key whitelist", "session key whitelist", "turn key whitelist",
        "item_id uniqueness", "manifest/public agreement", "hidden bundle presence",
        "banned substrings",
    ]}
