"""What the campaign already knows, for the summary and transcription steps: the names in its wiki
and the summary of the session before."""
import glob
import os
import re
import string

LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def wiki_names(campaign, skip=("events", "assets")):
    """Display names of the campaign's wiki entries, taken from each file's first heading. Entries
    from the latest sessions come first, judged by the highest "Session N" the entry mentions
    (update_wiki.py prefixes each fact with one), then by when the file last changed. Event entries
    are left out: their titles describe what happened rather than naming anyone or anything."""
    entries = []
    for path in glob.glob(os.path.join("campaigns", campaign, "wiki", "*", "*.md")):
        if os.path.basename(os.path.dirname(path)) in skip:
            continue
        try:
            with open(path, "r", encoding="utf-8") as entry:
                text = entry.read()
            updated = os.path.getmtime(path)
        except OSError:
            continue
        heading = text.split("\n", 1)[0].strip()
        if heading.startswith("#") and heading.lstrip("#").strip():
            name = heading.lstrip("#").strip()
        else:
            name = string.capwords(os.path.splitext(os.path.basename(path))[0].replace("_", " "))
        latest_session = max((int(number) for number in re.findall(r"Session (\d+)", text)), default=0)
        entries.append((latest_session, updated, name))
    return [name for _, _, name in sorted(entries, key=lambda entry: (-entry[0], -entry[1]))]


def previous_summary(campaign, session_num, max_chars=6000):
    """(session number, text) for the latest summary before session_num, or (None, ""). Keeps the
    narrative summary and open items sections when it can find them, and turns markdown links
    into plain text."""
    sessions = os.path.join("campaigns", campaign, "sessions")
    try:
        earlier = sorted(int(name) for name in os.listdir(sessions) if name.isdigit() and int(name) < session_num)
    except OSError:
        return None, ""
    for number in reversed(earlier):
        path = os.path.join(sessions, str(number).zfill(3), "summary.md")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as summary:
                text = LINK.sub(r"\1", summary.read())
            break
    else:
        return None, ""
    sections = re.split(r"(?m)^(?=## )", text)
    wanted = [section.strip() for section in sections
              if re.match(r"## .*(summary|open items|quest hooks)", section, re.IGNORECASE)]
    return number, ("\n\n".join(wanted) if wanted else text.strip())[:max_chars]
