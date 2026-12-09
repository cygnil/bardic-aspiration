#!/usr/bin/env python3
"""Finds a session's highlights, for the recap and the graphs, in two passes.

1. Laughter. MIT's AudioSet classifier scores the recording for laughter second by second, and
   each line gets the most laughter heard while it is said or in the 3 s after it
   (meta_metrics.laughter). In netherdeep's recordings these scores stay low, since the table's
   laughter mostly sits under speech, so what counts is how a line ranks within its session: the
   summary's quotes in session 13 ranked at the 87th percentile. The per-second scores go to
   reactions.json for the graphs.
2. Highlights. An LLM reads the transcript 2.5 minutes at a time, with the lines followed by the
   session's strongest 5% of laughter marked, and returns highlight spans with a kind, score and
   reason, and what kind of scene each window is (transcript_annotated.json: highlights, scenes).

These replace per-line GPT-2 surprisal and BART humor, drama and in-character scores, which
carried almost no signal on lines a few words long."""

from utils import get_api_client
from transcript_text import cast_list, format_timestamp, load_registry, segment_times, speaker_labeler
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time

import numpy as np

REACTION_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
LAUGHTER_LABELS = ("Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle")
KINDS = ("funny", "dramatic", "surprising", "roleplay")
MODES = ("roleplay", "combat", "exploration", "planning", "table talk")
HIGHLIGHT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["highlights", "mode"],
    "properties": {
        "highlights": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["first_line", "last_line", "kind", "score", "reason"],
            "properties": {"first_line": {"type": "integer"}, "last_line": {"type": "integer"},
                           "kind": {"type": "string", "enum": list(KINDS)}, "score": {"type": "integer"},
                           "reason": {"type": "string"}}}},
        "mode": {"type": "string", "enum": list(MODES)},
    },
}


def calculate_wps(segments):
    for seg in segments:
        start, end = segment_times(seg)
        words = len(seg.get("text", "").split())
        seg.setdefault("transcription_metrics", {})["wps"] = round(words / (end - start), 2) if end > start else 0.0
    return segments


def laughter_timeline(audio, device, window=2.0, hop=1.0, batch_size=64):
    """Laughter probability for each `window`-second stretch of 16 kHz audio, every `hop` seconds:
    the highest of the AudioSet laughter labels."""
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    extractor = ASTFeatureExtractor.from_pretrained(REACTION_MODEL)
    model = ASTForAudioClassification.from_pretrained(REACTION_MODEL).to(device).eval()
    if device == "cuda":
        model = model.half()
    columns = [index for index, name in model.config.id2label.items() if name in LAUGHTER_LABELS]
    rate = extractor.sampling_rate
    starts = np.arange(0, max(len(audio) / rate - window, 0) + hop, hop)
    timeline = []
    for first in range(0, len(starts), batch_size):
        clips = [np.array(audio[int(start * rate):int((start + window) * rate)]) for start in starts[first:first + batch_size]]
        features = extractor(clips, sampling_rate=rate, return_tensors="pt")["input_values"].to(device)
        with torch.no_grad():
            logits = model(features.half() if device == "cuda" else features).logits.float()
        timeline.append(torch.sigmoid(logits[:, columns]).max(dim=1).values.cpu().numpy())
    return np.round(np.concatenate(timeline), 3) if timeline else np.zeros(0)


def recording_stamp(path):
    stat = os.stat(path)
    return {"size": stat.st_size, "mtime": int(stat.st_mtime)}


def saved_laughter(reactions_path, audio_path):
    """The laughter timeline in reactions.json, if an earlier run scored this same recording with
    the same model, so re-running the highlight pass doesn't listen to the whole session again."""
    try:
        with open(reactions_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("model") == REACTION_MODEL and saved.get("source") == recording_stamp(audio_path):
            return np.asarray(saved["laughter"], dtype=float)
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    return None


def line_laughter(segments, timeline, hop=1.0, after=3.0):
    """The most laughter heard during each line or in the `after` seconds following it."""
    scores = []
    for seg in segments:
        start, end = segment_times(seg)
        first, last = int(start // hop), int((end + after) // hop)
        stretch = timeline[first:last + 1]
        scores.append(round(float(stretch.max()), 3) if len(stretch) else 0.0)
    return scores


def transcript_windows(segments, length=150.0, step=120.0):
    """(first, last) line indices of overlapping stretches of transcript `length` seconds long,
    starting every `step` seconds, so a highlight across a boundary is seen whole at least once."""
    starts = [segment_times(seg)[0] for seg in segments]
    if not starts:
        return []
    windows, begin = [], 0.0
    while begin <= starts[-1]:
        members = [index for index, start in enumerate(starts) if begin <= start < begin + length]
        if members and (not windows or members[-1] > windows[-1][1]):
            windows.append((members[0], members[-1]))
        begin += step
    return windows


def window_text(segments, first, last, label, laughing):
    lines = []
    for index in range(first, last + 1):
        seg = segments[index]
        marker = " (table laughs)" if index in laughing else ""
        lines.append(f"[{index}] {format_timestamp(segment_times(seg)[0])} {label(seg.get('speaker'))}: "
                     f"{seg.get('text', '').strip()}{marker}")
    return "\n".join(lines)


def clean_reply(reply, first, last, segments, max_seconds=40.0):
    """The reply's highlights that lie inside the window, with times, and its scene mode."""
    highlights = []
    for item in reply.get("highlights") or []:
        try:
            start_line, end_line = int(item["first_line"]), int(item["last_line"])
            score = int(item.get("score", 0))
        except (KeyError, TypeError, ValueError):
            continue
        start_line, end_line = max(start_line, first), min(end_line, last)
        if start_line > end_line or item.get("kind") not in KINDS:
            continue
        start = segment_times(segments[start_line])[0]
        while end_line > start_line and segment_times(segments[end_line])[1] - start > max_seconds:
            end_line -= 1
        highlights.append({"first_line": start_line, "last_line": end_line, "start": round(start, 2),
                           "end": round(segment_times(segments[end_line])[1], 2), "kind": item["kind"],
                           "score": max(1, min(10, score)), "reason": str(item.get("reason", "")).strip()})
    mode = reply.get("mode") if reply.get("mode") in MODES else None
    return highlights, mode


def merge_highlights(highlights):
    """Keeps the best-scoring of any highlights that share lines (overlapping windows find some
    twice), in time order."""
    kept = []
    for item in sorted(highlights, key=lambda h: (-h["score"], h["first_line"])):
        if all(item["last_line"] < other["first_line"] or item["first_line"] > other["last_line"] for other in kept):
            kept.append(item)
    return sorted(kept, key=lambda h: h["first_line"])


def scene_spans(windows, modes, segments, step=120.0):
    """Consecutive windows of the same mode joined into scenes: [{"start", "end", "mode"}]."""
    scenes = []
    for (first, last), mode in zip(windows, modes):
        if not mode:
            continue
        start, end = segment_times(segments[first])[0], segment_times(segments[last])[1]
        if scenes and scenes[-1]["mode"] == mode and start <= scenes[-1]["end"] + step:
            scenes[-1]["end"] = round(max(scenes[-1]["end"], end), 2)
        else:
            if scenes:
                start = max(start, scenes[-1]["end"])
            scenes.append({"start": round(start, 2), "end": round(end, 2), "mode": mode})
    return scenes


def find_highlights(client, model, segments, label, laughing, workers=6, chat=None, cast=""):
    from llm_json import chat_json
    chat = chat or chat_json
    with open(os.path.join("prompts", "highlighter.txt"), "r", encoding="utf-8") as f:
        system = f.read()
    if cast:
        system += f"\n\nThe players, the characters they play, and their pronouns:\n{cast}\n"
    windows = transcript_windows(segments)
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def review(window):
        first, last = window
        try:
            reply, used = chat(client, model, system, window_text(segments, first, last, label, laughing),
                               schema=HIGHLIGHT_SCHEMA, name="highlights", reasoning_effort="low")
        except Exception as error:
            print(f"   ⚠️ Lines {first}-{last}: {error}")
            return None, None, None
        return (*clean_reply(reply, first, last, segments), used)

    print(f"🎬 Reading {len(windows)} windows of transcript with '{model}'...")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(review, windows))
    highlights, modes, failed = [], [], 0
    for found, mode, used in results:
        failed += found is None
        highlights += found or []
        modes.append(mode)
        for key in usage:
            usage[key] += getattr(used, key, 0) or 0
    if failed:
        print(f"   ⚠️ {failed} of {len(windows)} windows failed and have no highlights.")
    return merge_highlights(highlights), scene_spans(windows, modes, segments), usage


def process_annotation(campaign_name, session_num, api_url=None, api_key=None, model_name="qwen2.5",
                       skip_llm=False, workers=6):
    target_dir = os.path.join("campaigns", campaign_name, "sessions", f"{str(session_num).zfill(3)}")
    input_path = os.path.join(target_dir, "transcript.json")
    if not os.path.exists(input_path):
        print(f"❌ Error: Target reference path '{input_path}' not found. You must run transcribe.py first.")
        sys.exit(1)
    with open(input_path, "r", encoding="utf-8") as f:
        session_manifest = json.load(f)
    segments = calculate_wps(session_manifest.get("transcript", []))

    laughter = [0.0] * len(segments)
    audio_path = session_manifest.get("session_file")
    reactions_path = os.path.join(target_dir, "reactions.json")
    if audio_path and os.path.isfile(audio_path):
        timeline = saved_laughter(reactions_path, audio_path)
        if timeline is not None:
            print("😂 Reusing the laughter scores in reactions.json (same recording).")
        else:
            import torch
            from audio_io import load_audio
            started = time.time()
            print(f"😂 Listening for laughter in {audio_path}...")
            timeline = laughter_timeline(load_audio(audio_path), "cuda" if torch.cuda.is_available() else "cpu")
            with open(reactions_path, "w", encoding="utf-8") as f:
                json.dump({"model": REACTION_MODEL, "source": recording_stamp(audio_path), "hop": 1.0, "window": 2.0,
                           "laughter": timeline.tolist()}, f)
            print(f"✅ Laughter scored. ({time.time() - started:.0f}s)")
        laughter = line_laughter(segments, timeline)
    else:
        print(f"⚠️ Recording not found ({audio_path}); skipping laughter.")
    for seg, score in zip(segments, laughter):
        seg["meta_metrics"] = {"laughter": score}

    highlights, scenes = [], []
    if not skip_llm:
        cutoff = float(np.percentile(laughter, 95)) if any(laughter) else 1.0
        laughing = {index for index, score in enumerate(laughter) if score >= cutoff and score > 0}
        registry = load_registry(campaign_name)
        label = speaker_labeler(session_manifest.get("speaker_identities") or {}, registry)
        client = get_api_client(api_url=api_url, api_key=api_key)
        highlights, scenes, usage = find_highlights(client, model_name, segments, label, laughing, workers,
                                                    cast=cast_list(registry))
        for item in highlights:
            item["laughter"] = max(laughter[item["first_line"]:item["last_line"] + 1])
        print(f"✅ {len(highlights)} highlights ({usage['prompt_tokens']} prompt and {usage['completion_tokens']} completion tokens).")
        for item in sorted(highlights, key=lambda h: -h["score"])[:8]:
            print(f"   {item['score']:>2} {format_timestamp(item['start'])} {item['kind']}: {item['reason']}")

    session_manifest["transcript"] = segments
    session_manifest["highlights"] = highlights
    session_manifest["scenes"] = scenes
    output_json_path = os.path.join(target_dir, "transcript_annotated.json")
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(session_manifest, f, indent=4, ensure_ascii=False)
    print(f"🎉 Success! Annotated data saved to: {output_json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score laughter and find the highlights in a session transcript.")
    parser.add_argument("campaign", help="Name of the campaign (e.g. 'netherdeep')")
    parser.add_argument("session", type=int, help="Session number (e.g. 1)")
    parser.add_argument("-m", "--model", default="qwen2.5", help="Model for the highlight pass (default: qwen2.5).")
    parser.add_argument("-u", "--api-url", help="API URL for remote inference.")
    parser.add_argument("-k", "--api-key", help="API Key for remote inference.")
    parser.add_argument("--local", action="store_true", help="Force local inference usage and ignore defaults.json API URLs.")
    parser.add_argument("--skip-llm", action="store_true", help="Only score laughter; find no highlights.")
    parser.add_argument("--workers", type=int, default=6, help="Transcript windows sent to the model at once (default: 6).")
    from utils import apply_defaults
    apply_defaults(parser, 'annotate.py')
    args = parser.parse_args()
    if args.local:
        args.api_url = None
        args.api_key = None

    process_annotation(args.campaign, args.session, args.api_url, args.api_key, args.model, args.skip_llm, args.workers)
