#!/usr/bin/env python3
"""Cuts an audio recap of a session from its best moments.

Candidate clips are annotate.py's highlights and the summary's quotes, found in the transcript.
The LLM director ranks them, with the summary (and the next session's, with --next) for context;
Python then takes clips in rank order until the target length is filled, so the LLM never has to
add up durations. A clip runs from the first line of its moment to the last, so a joke keeps its
setup, padded by 200 ms either side, plus 1.5 s when the table laughs after it."""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from pydub import AudioSegment

from llm_json import chat_json
from quote_check import QUOTE_LINE, find_quote, seconds, words
from transcript_text import format_timestamp, load_registry, segment_times, speaker_labeler
from utils import get_api_client

CROSSFADE_DURATION = 50
PAD = 0.2           # seconds either side of a clip, so first and last words aren't clipped
LAUGH_TAIL = 1.5    # seconds kept after a clip the table laughs at
MIN_CLIP, MAX_CLIP = 1.5, 30.0
MAX_CANDIDATES = 60   # clips shown to the director
DIRECTOR_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ranked"],
                   "properties": {"ranked": {"type": "array", "items": {"type": "integer"}}}}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def quote_spans(summary_text, segments):
    """(first, last) line indices of each summary quote found in the transcript."""
    segment_words = [words(seg.get("text", "")) for seg in segments]
    starts = [segment_times(seg)[0] for seg in segments]
    spans = []
    for row in (summary_text or "").split("\n"):
        match = QUOTE_LINE.match(row)
        quote = words(match.group("quote")) if match else []
        found = find_quote(quote, segment_words, starts, seconds(match.group("time"))) if quote else None
        if found:
            spans.append((min(found), max(found)))
    return spans


def build_candidates(segments, highlights, quotes):
    """Candidate clips from highlights and quoted lines, overlapping ones joined, with times."""
    items = [{"first_line": h["first_line"], "last_line": h["last_line"], "kind": h.get("kind", "highlight"),
              "score": h.get("score", 5), "reason": h.get("reason", "")} for h in highlights]
    items += [{"first_line": first, "last_line": last, "kind": "quote", "score": 5, "reason": "quoted in the summary"}
              for first, last in quotes]
    merged = []
    for item in sorted(items, key=lambda i: (i["first_line"], -i["last_line"])):
        if merged and item["first_line"] <= merged[-1]["last_line"]:
            last = merged[-1]
            last["last_line"] = max(last["last_line"], item["last_line"])
            last["score"] = max(last["score"], item["score"])
            last["quoted"] = last["quoted"] or item["kind"] == "quote"
            if last["kind"] == "quote" and item["kind"] != "quote":
                last["kind"], last["reason"] = item["kind"], item["reason"]
        else:
            merged.append(dict(item, quoted=item["kind"] == "quote"))

    laughter = [seg.get("meta_metrics", {}).get("laughter", 0.0) for seg in segments]
    laughing = float(np.percentile(laughter, 95)) if any(laughter) else float("inf")
    clips = []
    for item in merged:
        first, last = item["first_line"], item["last_line"]
        start = max(0.0, segment_times(segments[first])[0] - PAD)
        while last > first and segment_times(segments[last])[1] + PAD - start > MAX_CLIP:
            last -= 1
        end = segment_times(segments[last])[1] + PAD
        loudest = max(laughter[first:last + 1])
        if loudest > 0 and loudest >= laughing:
            end += LAUGH_TAIL
        if MIN_CLIP <= end - start <= MAX_CLIP + LAUGH_TAIL:
            clips.append(dict(item, last_line=last, start=round(start, 2), end=round(end, 2),
                              duration=round(end - start, 1), laughter=loudest))
    return clips


def shortlist(clips, limit=MAX_CANDIDATES):
    """The summary's quotes and then the best-scoring clips, the most laughed-at first among equal
    scores, up to `limit` in all and in time order, so the director's prompt fits a local model."""
    if len(clips) <= limit:
        return clips
    best = sorted(clips, key=lambda clip: (not clip["quoted"], -clip["score"], -clip["laughter"]))
    return sorted(best[:limit], key=lambda clip: clip["start"])


def fallback_candidates(segments, count=MAX_CANDIDATES):
    """Single lines of 2 s or more when there are no highlights or quotes: those followed by the
    most laughter, or else lines spread evenly through the session."""
    usable = [index for index, seg in enumerate(segments) if segment_times(seg)[1] - segment_times(seg)[0] >= 2.0]
    if any(segments[index].get("meta_metrics", {}).get("laughter") for index in usable):
        usable = sorted(usable, key=lambda index: -segments[index]["meta_metrics"].get("laughter", 0.0))[:count]
    else:
        usable = usable[::max(1, len(usable) // count)]
    return build_candidates(segments, [{"first_line": index, "last_line": index, "kind": "line", "score": 1, "reason": ""}
                                       for index in sorted(usable)], [])


def spacing(clips, target, session_length):
    """How far apart to keep the recap's clips at first: half the session's length divided by about
    how many clips the recap will hold, so they come from all through the session."""
    if not clips:
        return 0.0
    typical = float(np.median([clip["duration"] for clip in clips]))
    return session_length / (2 * max(1.0, target / typical))


def fill(order, clips, target, gap=0.0):
    """Clip indices taken in `order` until their total is about `target` seconds (up to 10% over),
    in time order. A first pass skips clips starting within `gap` seconds of one already taken, so
    the recap isn't all from one part of the session; a second pass fills any time left."""
    chosen, total = [], 0.0
    for keep_apart in ((gap, 0.0) if gap else (0.0,)):
        for index in order:
            if total >= target * 0.95:
                break
            clip = clips[index]
            if index in chosen or total + clip["duration"] > target * 1.1:
                continue
            if any(abs(clip["start"] - clips[other]["start"]) < keep_apart for other in chosen):
                continue
            chosen.append(index)
            total += clip["duration"]
    return sorted(chosen, key=lambda index: clips[index]["start"])


def media_tool(command):
    """The output of an ffmpeg or ffprobe command, or a RuntimeError carrying the tool's own error message."""
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        message = result.stderr.decode(errors="replace").strip() or f"exit status {result.returncode}"
        raise RuntimeError(f"{command[0]}: {message}")
    return result.stdout


def recording_format(path):
    """(sample rate, channels) of a recording's first audio stream."""
    streams = json.loads(media_tool(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                     "stream=sample_rate,channels", "-of", "json", path])).get("streams")
    if not streams:
        raise RuntimeError(f"{path} has no audio stream")
    return int(streams[0]["sample_rate"]), int(streams[0]["channels"])


def load_clip(path, start, end, rate, channels, lead=0.5):
    """The stretch of a recording from `start` to `end` seconds, decoded on its own: ffmpeg seeks
    straight to it instead of decoding the hours before it, so a recap never holds the whole session
    in memory. The samples match a full decode, in constant- and variable-bitrate MP3s alike. It
    seeks `lead` seconds early and drops them, because an MP3 decoder's first frames after a seek
    come out slightly different."""
    lead = min(lead, start)
    data = media_tool(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start - lead:.3f}", "-i", path,
                       "-ss", f"{lead:.3f}", "-t", f"{end - start:.3f}",
                       "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(rate), "-ac", str(channels), "-"])
    return AudioSegment(data=data, sample_width=2, frame_rate=rate, channels=channels)


def splice(path, spans, crossfade=CROSSFADE_DURATION):
    """The (start, end) stretches of a recording, in the order given, joined with short crossfades."""
    rate, channels = recording_format(path)
    mix = AudioSegment.empty()
    for start, end in spans:
        clip = load_clip(path, start, end, rate, channels)
        mix = mix.append(clip, crossfade=min(crossfade, len(clip) // 3, len(mix))) if len(mix) else clip
    return mix


def clip_text(clip, segments, label, limit=400):
    text = " / ".join(f"{label(segments[index].get('speaker'))}: {segments[index].get('text', '').strip()}"
                      for index in range(clip["first_line"], clip["last_line"] + 1))
    return text if len(text) <= limit else text[:limit] + "..."


def rank_clips(client, model_name, clips, segments, label, summary_text, next_session_text, target_length):
    """Clip indices best first: the director's ranking, then any it left out, by score."""
    print(f"🤖 [Agent: Director] Ranking {len(clips)} candidate clips with '{model_name}'...")
    with open(os.path.join("prompts", "director.txt"), "r", encoding="utf-8") as prompt_file:
        prompt = prompt_file.read().replace("{target}", str(target_length))
    listing = [{"id": index, "time": format_timestamp(clip["start"]), "seconds": clip["duration"], "kind": clip["kind"],
                "why": clip["reason"], "lines": clip_text(clip, segments, label)} for index, clip in enumerate(clips)]
    payload = ""
    if summary_text:
        payload += f"Session Summary:\n{summary_text}\n\n"
    if next_session_text:
        payload += f"Next Session Preview (Crucial Context):\n{next_session_text}\n\n"
    payload += "Candidate Clips:\n" + "\n".join(json.dumps(item, ensure_ascii=False) for item in listing)
    ranked = []
    try:
        reply, usage = chat_json(client, model_name, prompt, payload, schema=DIRECTOR_SCHEMA, name="ranking", reasoning_effort="low")
        if usage:
            print(f"   ({getattr(usage, 'prompt_tokens', '?')} prompt and {getattr(usage, 'completion_tokens', '?')} completion tokens)")
        for index in reply.get("ranked", []):
            if isinstance(index, int) and 0 <= index < len(clips) and index not in ranked:
                ranked.append(index)
    except Exception as e:
        print(f"⚠️ Director failed ({e}); ranking clips by highlight score instead.")
    rest = sorted((index for index in range(len(clips)) if index not in ranked), key=lambda index: -clips[index]["score"])
    return ranked + rest


# --- RUNTIME ENGINE ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D&D Cinematic Post-Session Audio Compiler.")
    parser.add_argument("campaign", help="Name of the campaign (e.g. 'netherdeep')")
    parser.add_argument("session", type=int, help="Session number (e.g. 1)")
    parser.add_argument("-a", "--audio", help="Path to the original master audio file (.mp3/.wav). If not provided, will attempt to read from the transcript.")
    parser.add_argument("-n", "--next", action="store_true", help="Peek at session_num + 1 recap summary to target foreshadowing.")
    parser.add_argument("-l", "--length", type=int, default=90, help="Target recap duration in seconds (default: 90).")
    parser.add_argument("-m", "--model", default="qwen2.5", help="Target LLM model (default: qwen2.5).")
    parser.add_argument("-u", "--api-url", help="Optional remote API base URL.")
    parser.add_argument("-k", "--api-key", help="Optional API key for the remote endpoint.")
    parser.add_argument("--local", action="store_true", help="Force local inference usage and ignore defaults.json API URLs.")

    from utils import apply_defaults
    apply_defaults(parser)
    args = parser.parse_args()

    if args.local:
        args.api_url = None
        args.api_key = None

    # Directory structures
    session_str = f"{str(args.session).zfill(3)}"
    target_dir = os.path.join("campaigns", args.campaign, "sessions", session_str)

    transcript_path = os.path.join(target_dir, "transcript_annotated.json")
    if not os.path.exists(transcript_path):
        transcript_path = os.path.join(target_dir, "transcript.json")
        if not os.path.exists(transcript_path):
            print(f"❌ Error: Could not find transcript in {target_dir}")
            sys.exit(1)

    summary_path = os.path.join(target_dir, "summary.md")
    output_path = os.path.join(target_dir, "recap.mp3")

    session_package = load_json(transcript_path)

    audio_path = args.audio
    if not audio_path:
        audio_path = session_package.get("session_file")
        if not audio_path:
            print(f"❌ Error: Master audio file not provided (-a) and not found in transcript.")
            sys.exit(1)

    if not os.path.exists(audio_path):
        # Fallback to local execution directory if it's a relative path from transcription
        audio_fallback = os.path.join(os.getcwd(), os.path.basename(audio_path))
        if os.path.exists(audio_fallback):
            audio_path = audio_fallback
        else:
            print(f"❌ Error: Master audio file '{audio_path}' not found on disk.")
            sys.exit(1)
    if os.path.isdir(audio_path):
        # transcribe.py records the folder when a session was transcribed from separate tracks
        print(f"❌ Error: '{audio_path}' is a folder of separate tracks. Mix them into one recording and pass it with -a.")
        sys.exit(1)

    summary_text = ""
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_text = f.read()

    next_session_text = ""
    if args.next:
        next_session_num = args.session + 1
        next_session_str = f"{str(next_session_num).zfill(3)}"
        next_dir = os.path.join("campaigns", args.campaign, "sessions", next_session_str)
        # Just grab the summary itself so it knows what actually happened!
        next_summary_path = os.path.join(next_dir, "summary.md")

        if os.path.exists(next_summary_path):
            with open(next_summary_path, "r", encoding="utf-8") as f:
                next_session_text = f.read()
            print(f"👁️ Foreshadowing enabled: Loaded future knowledge from Session {next_session_num}.")
        else:
            print(f"⚠️ Warning: --next requested, but session '{next_session_str}' summary not found. Proceeding without foreshadowing context.")

    segments = session_package.get("transcript", [])
    clips = shortlist(build_candidates(segments, session_package.get("highlights") or [], quote_spans(summary_text, segments)))
    if not clips:
        print("⚠️ No highlights or summary quotes to choose from (run annotate.py); offering single lines instead.")
        clips = fallback_candidates(segments)
    if not clips:
        print("❌ The transcript has no lines long enough to use.")
        sys.exit(1)

    client = get_api_client(api_url=args.api_url, api_key=args.api_key)
    label = speaker_labeler(session_package.get("speaker_identities") or {}, load_registry(args.campaign))
    ranking = rank_clips(client, args.model, clips, segments, label, summary_text, next_session_text, args.length)
    chosen = fill(ranking, clips, args.length, spacing(clips, args.length, segment_times(segments[-1])[1]))

    print(f"✂️ Splicing {len(chosen)} clips from {audio_path} together with crossfades...")
    for index in chosen:
        clip_meta = clips[index]
        print(f"   ↳ [{format_timestamp(clip_meta['start'])}] {clip_meta['duration']}s {clip_meta['kind']}: "
              f"{clip_meta['reason'] or clip_text(clip_meta, segments, label, 80)}")
    try:
        recap_mix = splice(audio_path, [(clips[index]["start"], clips[index]["end"]) for index in chosen])
    except RuntimeError as e:
        print(f"❌ Error: Couldn't cut clips from '{audio_path}': {e}")
        sys.exit(1)

    print(f"💾 Exporting finalized compilation mix track out...")
    recap_mix.export(output_path, format="mp3", bitrate="192k")

    runtime_seconds = round(len(recap_mix) / 1000, 2)
    print(f"\n🎉 Success! Audio recap constructed: {output_path} ({runtime_seconds}s long)")
