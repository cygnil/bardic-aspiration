"""Speaker names and timestamps for the transcript text the LLM steps read (summarize.py,
recap.py, add_to_wiki.py and diarize.py)."""
import json
import os

UNKNOWN_NAMES = {"", "unknown", "unknown_speaker", "none"}


def format_timestamp(seconds):
    """Seconds as H:MM:SS, the form the prompts ask for. Rounds down, so a link made from it
    (see summarize.py) starts just before the line rather than after it."""
    total = max(0, int(seconds or 0))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def segment_times(segment):
    """A segment's (start, end) in seconds, from its "transcription_metrics" or, failing that,
    from the segment itself."""
    metrics = segment.get("transcription_metrics") or {}
    start = metrics.get("start", segment.get("start")) or 0.0
    end = metrics.get("end", segment.get("end")) or start
    return float(start), float(end)


def merge_turns(segments, max_gap=3.0, max_duration=60.0):
    """Joins consecutive lines from the same speaker into turns, so the LLM reads one labelled line
    per turn rather than one per Whisper segment. A pause longer than max_gap seconds, or a turn
    reaching max_duration seconds, starts a new turn, which keeps turn start times useful as
    timestamps. Returns dicts with "speaker", "text", "start" and "end"."""
    turns = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        start, end = segment_times(segment)
        last = turns[-1] if turns else None
        if (last and last["speaker"] == segment.get("speaker") and start - last["end"] <= max_gap
                and end - last["start"] <= max_duration):
            last["text"] += " " + text
            last["end"] = max(last["end"], end)
        else:
            turns.append({"speaker": segment.get("speaker"), "text": text, "start": start, "end": end})
    return turns


def load_registry(campaign):
    """The campaign's campaign_registry.json, or an empty registry if it has none."""
    path = os.path.join("campaigns", campaign, "campaign_registry.json")
    try:
        with open(path, "r", encoding="utf-8") as registry:
            return json.load(registry)
    except FileNotFoundError:
        return {}


def is_dungeon_master(player):
    return "master" in str(player.get("type", "")).lower()


def is_resolved(tag, name):
    """Whether a speaker_identities entry names someone: not empty, "Unknown" or the tag itself."""
    return isinstance(name, str) and name.strip().lower() not in UNKNOWN_NAMES and name.strip() != tag


def player_lookup(registry):
    """Maps each player's name and character names, lowercased, to that player's entry."""
    lookup = {}
    for player in registry.get("players", []):
        if not player.get("player_name"):
            continue
        for key in ("character_full_name", "character_short_name", "player_name"):
            if player.get(key):
                lookup[player[key].strip().lower()] = player
    return lookup


def speaker_labeler(identities, registry):
    """Returns a function from a segment's speaker tag to the label the LLM sees: "Morgan (Laurus)"
    for a player, "Kit (DM)" for the Dungeon Master, a name missing from the registry as it is, and
    the tag itself while it is unmapped. A multi-track tag that is a player's name maps directly."""
    players = player_lookup(registry)

    def label_for(player):
        name = player["player_name"]
        if is_dungeon_master(player):
            return f"{name} (DM)"
        character = player.get("character_short_name") or player.get("character_full_name")
        return f"{name} ({character})" if character else name

    def label(tag):
        tag = tag or "UNKNOWN_SPEAKER"
        name = identities.get(tag) if is_resolved(tag, identities.get(tag)) else tag
        player = players.get(name.strip().lower())
        return label_for(player) if player else name.strip()

    return label


def cast_list(registry):
    """The players and their characters, one per line, with pronouns where the registry has them."""
    def pronouns(value):
        return f" ({value})" if value else ""

    lines = []
    for player in registry.get("players", []):
        name = player.get("player_name")
        if not name:
            continue
        who = f"{name}{pronouns(player.get('player_pronouns'))}"
        if is_dungeon_master(player):
            lines.append(f"- {who} is the Dungeon Master, narrating and voicing the NPCs")
            continue
        full, short = player.get("character_full_name"), player.get("character_short_name")
        if not (full or short):
            lines.append(f"- {who}")
            continue
        called = f", called {short}" if full and short and short != full else ""
        lines.append(f"- {who} plays {full or short}{called}{pronouns(player.get('character_pronouns'))}")
    return "\n".join(lines)


def merge_speaker_names(identities, proposed, registry):
    """Adds the names in `proposed` (from the Scribe) for speakers `identities` has not resolved,
    keeping every existing match (voice biometrics or manual tagging). A proposed character name
    becomes its player's name; when the registry lists players, a name that isn't one of them
    (an NPC, say) is ignored. Returns the merged map and the tags it filled in."""
    players = player_lookup(registry)
    merged = dict(identities)
    filled = []
    for tag, name in proposed.items():
        if is_resolved(tag, merged.get(tag)) or not is_resolved(tag, name):
            continue
        name = name.strip()
        if players:
            player = players.get(name.lower())
            if not player:
                continue
            name = player["player_name"]
        merged[tag] = name
        filled.append(tag)
    return merged, filled
