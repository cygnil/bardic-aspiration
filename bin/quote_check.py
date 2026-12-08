"""Checks the quotes in a generated session summary against the transcript (see summarize.py).

A quote line looks like `"Quote" - Speaker (H:MM:SS)`, possibly in a list item or blockquote. Each
quote is looked up in the transcript. Its timestamp becomes the start of the line it came from,
and where the transcript has a different registry player saying it, the speaker becomes that
player's character, or "<name> (DM)" for the Dungeon Master. A quote the transcript doesn't
contain is removed."""
import difflib
import re

from transcript_text import format_timestamp, is_dungeon_master, is_resolved, player_lookup, segment_times

QUOTE_LINE = re.compile(
    r'^(?P<lead>[\s>*+\-\d.]*)(?P<open>["“])(?P<quote>.+?)(?P<close>["”])(?P<sep>\**\s*[-–—]+\s*)'
    r'(?P<speaker>.+?)(?P<gap>\s*)(?P<ts_open>[(\[])(?P<time>\d{1,2}:\d{2}(?::\d{2})?)(?P<ts_close>[)\]])(?P<tail>.*)$')
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
MIN_COVERAGE = 0.75   # share of the quote's words found, in order, in the transcript


def words(text):
    """Lowercase words without punctuation; "we're" becomes "were", as in the transcript."""
    text = LINK.sub(r"\1", str(text)).lower().replace("’", "").replace("‘", "").replace("'", "")
    return re.findall(r"[a-z0-9]+", text)


def seconds(timestamp):
    return sum(int(part) * 60 ** power for power, part in enumerate(reversed(timestamp.split(":"))))


def contains(haystack, needle):
    """Whether the word list `needle` appears as a run in `haystack`."""
    size = len(needle)
    return size > 0 and any(haystack[index:index + size] == needle for index in range(len(haystack) - size + 1))


def find_quote(quote_words, segment_words, starts, near=None):
    """The transcript lines holding the quote, as (index of the line it starts in, index of the line
    holding most of it), or None. Looks at runs of up to three lines, so a quote split across lines
    is found; prefers the most complete match, then the shortest run, then the one nearest `near`
    seconds, which picks the right one of a phrase said more than once."""
    key = {word for word in quote_words if len(word) > 2} or set(quote_words)
    best = None
    for index in range(len(segment_words)):
        if not segment_words[index]:
            continue
        for span in (1, 2, 3):
            if index + span > len(segment_words):
                break
            window, owners = [], []
            for line in range(index, index + span):
                window += segment_words[line]
                owners += [line] * len(segment_words[line])
            if len(key & set(window)) < 0.6 * len(key):
                continue
            blocks = [block for block in difflib.SequenceMatcher(None, quote_words, window, autojunk=False).get_matching_blocks() if block.size]
            coverage = sum(block.size for block in blocks) / len(quote_words)
            if coverage < MIN_COVERAGE:
                continue
            counts = {}
            for block in blocks:
                for position in range(block.b, block.b + block.size):
                    counts[owners[position]] = counts.get(owners[position], 0) + 1
            first = min(counts)
            distance = abs(starts[first] - near) if near is not None else 0
            rank = (round(coverage, 3), -span, -distance)
            if best is None or rank > best[0]:
                best = (rank, first, max(counts, key=lambda line: (counts[line], -line)))
    return best[1:] if best else None


def names_of(player):
    names = [player.get(key) for key in ("player_name", "character_full_name", "character_short_name")]
    return [words(name) for name in names + list(player.get("keywords", [])) if name and words(name)]


def mentions(claimed, player):
    return any(contains(claimed, name) or contains(name, claimed) for name in names_of(player))


def corrected_speaker(claimed, tag, identities, registry):
    """The speaker to write instead of `claimed`, or None when `claimed` agrees with the transcript
    or the transcript's speaker isn't a registry player, so can't be checked."""
    players = player_lookup(registry)
    name = identities.get(tag) if is_resolved(tag, identities.get(tag)) else tag
    player = players.get(str(name or "").strip().lower())
    if not player:
        return None
    claimed = words(claimed)
    if is_dungeon_master(player):
        # The Dungeon Master voices the NPCs, so any name but a player character's can be right
        player_characters = [entry for entry in registry.get("players", []) if not is_dungeon_master(entry)]
        if any(mentions(claimed, entry) for entry in player_characters):
            return f"{player['player_name']} (DM)"
        return None
    if mentions(claimed, player):
        return None
    return player.get("character_short_name") or player.get("character_full_name") or player["player_name"]


def check_quotes(markdown, transcript, identities, registry):
    """Returns the summary with its quote lines checked against the transcript, and a report with
    one entry per quote: its status ("ok", "retimed", "reattributed" or "removed") and a note."""
    if not transcript:
        return markdown, []
    segment_words = [words(segment.get("text", "")) for segment in transcript]
    starts = [segment_times(segment)[0] for segment in transcript]
    report, lines = [], []
    for line in markdown.split("\n"):
        match = QUOTE_LINE.match(line)
        quote_words = words(match.group("quote")) if match else []
        if not quote_words:
            lines.append(line)
            continue
        claimed_time = match.group("time")
        found = find_quote(quote_words, segment_words, starts, seconds(claimed_time))
        entry = {"quote": match.group("quote"), "claimed_speaker": match.group("speaker").strip(), "claimed_time": claimed_time}
        if not found:
            report.append({**entry, "status": "removed", "note": "not in the transcript"})
            continue
        first, holder = found
        time = format_timestamp(starts[first])
        retimed = abs(seconds(claimed_time) - int(starts[first])) > 2
        speaker = corrected_speaker(entry["claimed_speaker"], transcript[holder].get("speaker"), identities, registry)
        notes = []
        if retimed:
            notes.append(f"said at {time}, not {claimed_time}")
        if speaker:
            notes.append(f"the transcript has {speaker} saying it, not {entry['claimed_speaker']}")
        status = "reattributed" if speaker else "retimed" if retimed else "ok"
        report.append({**entry, "speaker": speaker or entry["claimed_speaker"], "time": time, "status": status, "note": "; ".join(notes)})
        lines.append(f"{match.group('lead')}{match.group('open')}{match.group('quote')}{match.group('close')}{match.group('sep')}"
                     f"{speaker or match.group('speaker')}{match.group('gap')}{match.group('ts_open')}{time}{match.group('ts_close')}{match.group('tail')}")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)), report
