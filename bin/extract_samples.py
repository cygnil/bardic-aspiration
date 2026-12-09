#!/usr/bin/env python3
"""Writes a sample of each speaker's voice to samples/<speaker>.mp3, for listening when naming
speakers. The clips are the ones match_speakers.py compares when diarization saved no voices."""

import argparse
import json
import os
import sys
import pydub

from voices import voice_clips


def extract_samples(campaign_name, session_num, min_sample_length=30000, min_confidence=0.7):
    session_str = f"{str(session_num).zfill(3)}"
    target_dir = os.path.join("campaigns", campaign_name, "sessions", session_str)
    transcript_path = os.path.join(target_dir, "transcript.json")

    if not os.path.exists(transcript_path):
        print(f"❌ Error: Transcript not found at {transcript_path}")
        sys.exit(1)

    with open(transcript_path, "r", encoding="utf-8") as f:
        session_manifest = json.load(f)

    processed_transcript = session_manifest.get("transcript", [])
    input_path = session_manifest.get("session_file")

    if not input_path or not os.path.exists(input_path):
        print(f"❌ Error: Master audio file not found at {input_path}")
        sys.exit(1)

    clips = voice_clips(processed_transcript, min_sample_length / 1000, min_confidence)
    if not clips:
        print("⚠️ No valid segments found for any speaker.")
        return

    print(f"⚡ Loading master audio: {input_path}")
    master_audio = pydub.AudioSegment.from_file(input_path)

    print("⚡ Extracting clean 2-8 s clips of each speaker...")
    samples_dir = os.path.join(target_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    pause = pydub.AudioSegment.silent(duration=300, frame_rate=master_audio.frame_rate)

    for spk, spans in sorted(clips.items()):
        combined_clip = pydub.AudioSegment.empty()
        for index, (start, end) in enumerate(spans):
            if index:
                combined_clip += pause
            combined_clip += master_audio[int(start * 1000):int(end * 1000)]
        total = sum(end - start for start, end in spans)
        print(f"   => {spk}: {len(spans)} clips, {total:.1f}s (target {min_sample_length / 1000:.0f}s)")
        combined_clip.export(os.path.join(samples_dir, f"{spk}.mp3"), format="mp3", bitrate="128k")

    print("🎉 Extraction complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract clean audio samples of each speaker.")
    parser.add_argument("campaign", help="Name of the campaign")
    parser.add_argument("session", type=int, help="Session number")
    parser.add_argument("-l", "--length", type=int, default=30000, help="Sample length per speaker in milliseconds (default: 30000)")
    parser.add_argument("-c", "--confidence", type=float, default=0.7, help="Lowest average word alignment score for a clip, 0-1 (default: 0.7)")
    from utils import apply_defaults
    apply_defaults(parser, 'extract_samples.py')
    args = parser.parse_args()

    extract_samples(args.campaign, args.session, args.length, args.confidence)
