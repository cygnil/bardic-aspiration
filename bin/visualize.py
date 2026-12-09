#!/usr/bin/env python3
"""Graphs a session: laughter and highlights over time, the pace of talk across the session's
scenes, and speaking time per player. Lines are averaged over 60 s, as single lines are too short
to read anything from."""

import argparse
import json
import os
import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

from transcript_text import segment_times

WINDOW = 60
KIND_COLORS = {"funny": "orange", "dramatic": "purple", "surprising": "red", "roleplay": "green"}
MODE_COLORS = {"roleplay": "#4caf50", "combat": "#e53935", "exploration": "#1e88e5", "planning": "#fdd835",
               "table talk": "#9e9e9e"}


def format_time(x, pos):
    """Formatter to convert seconds into HH:MM:SS format."""
    return str(datetime.timedelta(seconds=int(x)))


def rolling_mean(values, width=WINDOW):
    """Mean over a centred window of `width` samples, skipping NaN (seconds with no data)."""
    values = np.asarray(values, dtype=float)
    present = ~np.isnan(values)
    kernel = np.ones(width)
    sums = np.convolve(np.where(present, values, 0.0), kernel, mode="same")
    counts = np.convolve(present.astype(float), kernel, mode="same")
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def words_per_minute(segments, length):
    """Words spoken in each second, spread over each line's duration, as a per-minute rate."""
    words = np.zeros(length)
    for seg in segments:
        start, end = segment_times(seg)
        first, last = int(start), max(int(start) + 1, int(np.ceil(end)))
        if first < length:
            words[first:min(last, length)] += len(seg.get("text", "").split()) / (last - first)
    return rolling_mean(words) * 60


def laughter_per_second(target_dir, segments, length):
    """Laughter each second, from reactions.json, or else each line's laughter score over its
    seconds (NaN where no one speaks)."""
    try:
        with open(os.path.join(target_dir, "reactions.json"), "r", encoding="utf-8") as f:
            reactions = json.load(f)
        hop = float(reactions.get("hop", 1.0))
        timeline = np.asarray(reactions["laughter"], dtype=float)
        return np.interp(np.arange(length), np.arange(len(timeline)) * hop, timeline) if len(timeline) else None
    except (OSError, ValueError, KeyError):
        pass
    series, found = np.full(length, np.nan), False
    for seg in segments:
        score = seg.get("meta_metrics", {}).get("laughter")
        if score is None:
            continue
        start, end = segment_times(seg)
        series[int(start):min(length, int(np.ceil(end)) + 1)] = score
        found = True
    return series if found else None


def generate_graph(campaign_name, session_num):
    # Establish directory structures
    session_str = f"{str(session_num).zfill(3)}"
    target_dir = os.path.join("campaigns", campaign_name, "sessions", session_str)

    # Check for annotated first, fallback to standard transcript
    annotated_path = os.path.join(target_dir, "transcript_annotated.json")
    standard_path = os.path.join(target_dir, "transcript.json")
    metadata_path = os.path.join(target_dir, "session_info.json")

    if os.path.exists(annotated_path):
        input_path = annotated_path
    elif os.path.exists(standard_path):
        input_path = standard_path
    else:
        print(f"❌ Error: Found neither annotated nor core transcript in '{target_dir}'.")
        return

    graphs_dir = os.path.join(target_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    output_image_path_analytics = os.path.join(graphs_dir, "analytics_graph.png")
    output_image_path_speakers = os.path.join(graphs_dir, "speaker_time_graph.png")

    with open(input_path, "r", encoding="utf-8") as f:
        session_manifest = json.load(f)

    title = f"Session {session_num}"
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            title = json.load(f).get("title", title)

    transcript = session_manifest.get("transcript", [])

    if not transcript:
        print("❌ Error: Transcript is empty, nothing to graph.")
        return

    length = int(np.ceil(max(segment_times(seg)[1] for seg in transcript))) + 1
    seconds = np.arange(length)
    laughter = laughter_per_second(target_dir, transcript, length)
    highlights = session_manifest.get("highlights") or []
    scenes = session_manifest.get("scenes") or []

    # Create the analytics plot
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    fig1.suptitle(f"{title} - Session Analytics", fontsize=16)

    # Laughter (60 s average) with the highlights marked above it
    if laughter is not None:
        laughter = rolling_mean(laughter)
        ax1.plot(seconds, laughter, label="Laughter", color="orange")
    top = float(np.nanmax(laughter)) * 1.4 if laughter is not None and np.any(np.isfinite(laughter)) else 1.0
    top = top if top > 0 else 1.0
    for kind, color in KIND_COLORS.items():
        found = [h for h in highlights if h.get("kind") == kind]
        if found:   # a row of markers along the top, bigger for higher scores
            ax1.scatter([h["start"] for h in found], [top * 0.95] * len(found), marker="v", color=color, alpha=0.8,
                        s=[6 * h.get("score", 5) for h in found], label=f"{kind.capitalize()} highlight", zorder=3)
    ax1.set_ylim(0, top)
    ax1.set_ylabel(f"Laughter ({WINDOW} s average)")
    if laughter is not None or highlights:
        ax1.legend(loc="upper left", bbox_to_anchor=(0, 0.9), ncol=5, fontsize="small")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Pace of talk, over the scenes the highlight pass found
    for scene in scenes:
        ax2.axvspan(scene["start"], scene["end"], color=MODE_COLORS.get(scene["mode"], "#cccccc"), alpha=0.25, linewidth=0)
    ax2.plot(seconds, words_per_minute(transcript, length), color="black", linewidth=1, label="Words per minute")
    handles = [plt.Line2D([], [], color="black", linewidth=1, label="Words per minute")]
    handles += [Patch(color=MODE_COLORS[mode], alpha=0.4, label=mode.capitalize())
                for mode in MODE_COLORS if any(scene["mode"] == mode for scene in scenes)]
    ax2.legend(handles=handles, loc="upper right", fontsize="small")
    ax2.set_ylabel(f"Words per minute ({WINDOW} s average)")
    ax2.set_xlabel("Time (H:MM:SS)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(format_time))
    ax2.set_xlim(0, length)

    # Create the pie chart plot
    fig2 = plt.figure(figsize=(10, 10))
    ax3 = fig2.add_subplot(111)
    fig2.suptitle(f"{title} - Speaking Time", fontsize=16)

    # Process speaking time per speaker
    speaker_durations = {}
    speaker_identities = session_manifest.get("speaker_identities", {})
    for seg in transcript:
        speaker = seg.get("speaker", "UNKNOWN")
        # Map speaker key to actual name if available
        speaker = speaker_identities.get(speaker, speaker)
        # Ignore UNKNOWN or unresolved entries to keep the chart clean
        if speaker == "UNKNOWN" or "UNKNOWN_SPEAKER" in speaker or "Unknown" in speaker:
            continue
        start, end = segment_times(seg)
        if end > start:
            speaker_durations[speaker] = speaker_durations.get(speaker, 0) + end - start

    # Sort speakers by duration
    sorted_speakers = sorted(speaker_durations.items(), key=lambda x: x[1], reverse=True)
    speakers, durations = zip(*sorted_speakers) if sorted_speakers else ([], [])

    # Plot Speaker Time (Pie Chart)
    if sorted_speakers:
        def autopct_format(pct, allvals):
            absolute = int(pct/100.*sum(allvals))
            return f"{pct:.1f}%\n({format_time(absolute, None)})"

        ax3.pie(durations, labels=speakers, autopct=lambda pct: autopct_format(pct, durations),
                startangle=140, colors=plt.cm.Paired.colors, radius=0.7)
        ax3.set_title("Speaking Time by Player")
        ax3.axis('equal') # Equal aspect ratio ensures that pie is drawn as a circle.

    fig1.tight_layout()
    fig1.savefig(output_image_path_analytics, dpi=300)
    fig2.tight_layout()
    fig2.savefig(output_image_path_speakers, dpi=300)
    plt.close("all")
    print(f"🎉 Success! Graphs saved to: {graphs_dir}")

    md_output_path = os.path.join(target_dir, "graphs.md")
    with open(md_output_path, "w", encoding="utf-8") as f:
        f.write(f"# {title} - Session Graphs\n\n")
        f.write("## Analytics\n")
        f.write("![Analytics Graph](graphs/analytics_graph.png)\n\n")
        f.write("## Speaker Time\n")
        f.write("![Speaker Time Graph](graphs/speaker_time_graph.png)\n")
    print(f"🎉 Success! Markdown file saved to: {md_output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a graph of D&D session analytics.")
    parser.add_argument("campaign", help="Name of the campaign (e.g. 'netherdeep')")
    parser.add_argument("session", type=int, help="Session number (e.g. 1)")

    from utils import apply_defaults
    apply_defaults(parser, 'visualize.py')
    args = parser.parse_args()
    generate_graph(args.campaign, args.session)
