#!/usr/bin/env python3
"""Names a session's speakers by comparing their voices with the campaign's known voices: the
recordings in reference_audio/ and the voices saved from confirmed sessions (--confirm)."""

import argparse
import json
import os
import subprocess
import sys
import time
import torch
import numpy as np

from voices import (EMBEDDING_MODEL, UNKNOWN, centroid, known_voices, learn_voices, load_learned_voices,
                    match_voice, speech_seconds, voice_clips)

# Try strict importing to ensure environment has what we need
try:
    from pyannote.audio import Model, Inference
except ImportError:
    print("❌ Error: pyannote.audio not found. Check virtual environment.")
    sys.exit(1)

AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".flac", ".ogg")
SAMPLE_RATE = 16000


def load_secrets():
    try:
        with open("secrets.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def load_inference(hf_token):
    model = Model.from_pretrained(EMBEDDING_MODEL, token=hf_token)
    if model is None:
        raise RuntimeError(f"{EMBEDDING_MODEL} did not load")
    inference = Inference(model, window="whole")
    if torch.cuda.is_available():
        inference.to(torch.device("cuda"))
    return inference


def embed(inference, audio):
    """The voice embedding of an audio file, or of 16 kHz mono samples."""
    if not isinstance(audio, str):
        audio = {"waveform": torch.from_numpy(np.array(audio, dtype=np.float32))[None], "sample_rate": SAMPLE_RATE}
    vector = np.asarray(inference(audio), dtype=float)
    return vector.mean(axis=0) if vector.ndim > 1 else vector


def load_audio(path):
    """Decodes a whole recording to 16 kHz mono samples once, so clips can be cut from memory:
    cropping an MP3 clip by clip decodes it from the start each time."""
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                             "-ar", str(SAMPLE_RATE), "-"], capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype="<f4")


def session_voices(inference, target_dir, manifest):
    """Each speaker's voice in this session, and where it came from. Prefers the average voices
    diarization saved (speaker_embeddings.json), which cover everything a speaker said; otherwise
    embeds each speaker's cleanest 2-8 s lines (see voices.voice_clips) one by one and averages them;
    otherwise falls back to the speaker's whole sample file from extract_samples.py."""
    try:
        with open(os.path.join(target_dir, "speaker_embeddings.json"), "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("model") == EMBEDDING_MODEL and saved.get("embeddings"):
            return {tag: np.asarray(vector, dtype=float) for tag, vector in saved["embeddings"].items()}, "diarization"
    except (OSError, ValueError):
        pass

    found = {}
    audio_path = manifest.get("session_file")
    clips_by_speaker = voice_clips(manifest.get("transcript", []))
    if audio_path and os.path.isfile(audio_path) and clips_by_speaker:
        print(f"⚡ Decoding {audio_path} for voice clips...")
        audio = load_audio(audio_path)
        for tag, clips in clips_by_speaker.items():
            vectors = []
            for start, end in clips:
                clip = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
                if len(clip) < SAMPLE_RATE // 2:
                    continue
                try:
                    vectors.append(embed(inference, clip))
                except Exception as e:
                    print(f"  ⚠️ Could not embed {tag} at {start:.1f}s ({e})")
            voice = centroid(vectors)
            if voice is not None:
                found[tag] = voice
        if found:
            return found, "clips"

    samples_dir = os.path.join(target_dir, "samples")
    for sample_file in sorted(os.listdir(samples_dir)) if os.path.isdir(samples_dir) else []:
        if sample_file.endswith(".mp3"):
            try:
                found[os.path.splitext(sample_file)[0]] = embed(inference, os.path.join(samples_dir, sample_file))
            except Exception as e:
                print(f"  ⚠️ Could not process sample {sample_file} ({e})")
    return found, "samples"


def reference_voices(inference, ref_dir):
    vectors = {}
    for ref_file in sorted(os.listdir(ref_dir)) if os.path.isdir(ref_dir) else []:
        if ref_file.lower().endswith(AUDIO_EXTENSIONS):
            try:
                vectors[os.path.splitext(ref_file)[0]] = embed(inference, os.path.join(ref_dir, ref_file))
            except Exception as e:
                print(f"  ⚠️ Warning: Could not process reference {ref_file} ({e})")
    return vectors


def save_identities(target_dir, manifest, speaker_identities):
    manifest["speaker_identities"] = speaker_identities
    with open(os.path.join(target_dir, "transcript.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)
    # Keep the annotated copy's speaker map in step, without replacing its annotations
    annotated_path = os.path.join(target_dir, "transcript_annotated.json")
    if os.path.exists(annotated_path):
        with open(annotated_path, "r", encoding="utf-8") as f:
            annotated = json.load(f)
        annotated["speaker_identities"] = speaker_identities
        with open(annotated_path, "w", encoding="utf-8") as f:
            json.dump(annotated, f, indent=4, ensure_ascii=False)


def run_matching(campaign, session_num, threshold=0.55, margin=0.1, dry_run=False, confirm=False):
    start_time = time.time()
    campaign_dir = os.path.join("campaigns", campaign)
    target_dir = os.path.join(campaign_dir, "sessions", f"{str(session_num).zfill(3)}")
    ref_dir = os.path.join(campaign_dir, "reference_audio")
    transcript_path = os.path.join(target_dir, "transcript.json")

    if not os.path.exists(transcript_path):
        print("❌ Error: Main transcript.json not found for mapping.")
        sys.exit(1)
    with open(transcript_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    speaker_identities = manifest.get("speaker_identities", {})
    seconds = speech_seconds(manifest.get("transcript", []))

    # Voices from other sessions only, so re-matching a confirmed session isn't circular
    learned = {name: {session: vector for session, vector in sessions.items() if session != str(session_num)}
               for name, sessions in load_learned_voices(campaign_dir).items()}
    has_references = os.path.isdir(ref_dir) and any(f.lower().endswith(AUDIO_EXTENSIONS) for f in os.listdir(ref_dir))
    if not confirm and not has_references and not any(learned.values()):
        print(f"⚠️ Notice: No reference audio in {ref_dir} and no confirmed voices. Skipping automated biometric matching.")
        return

    hf_token = load_secrets().get("HF_TOKEN")
    if not hf_token or hf_token == "PASTE_YOUR_HUGGINGFACE_TOKEN_HERE":
        print("❌ Error: Valid HF_TOKEN required for PyAnnote embedding model in secrets.json")
        sys.exit(1)

    print("🧠 [Voice Biometrics] Loading PyAnnote Embedding Model...")
    try:
        inference = load_inference(hf_token)
    except Exception as e:
        print(f"❌ Error loading pyannote embedding model: {e}")
        print("Ensure your HF_TOKEN has accepted the user agreements for PyAnnote models on HuggingFace.")
        sys.exit(1)

    speaker_voices, source = session_voices(inference, target_dir, manifest)
    print(f"⚡ Session voices from {source}: {', '.join(sorted(speaker_voices)) or 'none'}")

    if confirm:
        names = learn_voices(campaign_dir, session_num, speaker_voices, speaker_identities, seconds)
        if names:
            print(f"✅ Saved session {session_num}'s voices for {', '.join(names)} to reference_audio/voices.json.")
        else:
            print("⚠️ No identified speakers with voices to save. Set speaker_identities first.")
        return

    print("⚡ Extracting vocal fingerprints from reference audio...")
    known = known_voices(reference_voices(inference, ref_dir), learned)
    if not known:
        print("⚠️ Notice: No valid reference voices. Skipping.")
        return
    confirmed = {name: len(sessions) for name, sessions in learned.items() if sessions}
    if confirmed:
        print("   Confirmed sessions per voice: " + ", ".join(f"{name} {count}" for name, count in sorted(confirmed.items())))

    print(f"⚡ Matching session speakers (similarity >= {threshold:.2f}, ahead of the next voice by >= {margin:.2f})...")
    matched_count = 0
    for tag in sorted(speaker_voices, key=lambda tag: -seconds.get(tag, 0.0)):
        if tag in UNKNOWN:
            continue
        spoken = f"{seconds.get(tag, 0.0) / 60:.1f} min"
        if speaker_identities.get(tag) and speaker_identities[tag] != tag:
            print(f"  ⏭️ {tag} ({spoken}) already mapped to {speaker_identities[tag]}")
            continue
        name, scores = match_voice(speaker_voices[tag], known, threshold, margin)
        ranked = ", ".join(f"{candidate} {score:.2f}" for score, candidate in scores[:3])
        if name:
            print(f"  ✅ {tag} ({spoken}) -> {name} ({ranked})")
            speaker_identities[tag] = name
            matched_count += 1
        else:
            print(f"  ❌ {tag} ({spoken}) -> unknown ({ranked})")

    if dry_run:
        print("Dry run: transcript.json unchanged.")
    else:
        save_identities(target_dir, manifest, speaker_identities)

    print(f"========================================================")
    print(f"🎙️ BIOMETRIC ASSIGNMENT COMPLETE ({time.time() - start_time:.2f}s)")
    print(f"Mapped {matched_count} identities automatically.")
    print(f"========================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Match a session's speakers to known voices using voice biometrics.")
    parser.add_argument("campaign", help="Campaign name")
    parser.add_argument("session", type=int, help="Session number")
    parser.add_argument("-t", "--threshold", type=float, default=0.55, help="Lowest similarity that counts as a match (default: 0.55)")
    parser.add_argument("--margin", type=float, default=0.1, help="How far the best voice must beat the next one (default: 0.1)")
    parser.add_argument("--dry-run", action="store_true", help="Print the matches without saving them.")
    parser.add_argument("--confirm", action="store_true", help="Save this session's voices under its current speaker_identities, which you have checked, to improve matching in later sessions.")
    from utils import apply_defaults
    apply_defaults(parser, 'match_speakers.py')
    args = parser.parse_args()

    run_matching(args.campaign, args.session, args.threshold, args.margin, args.dry_run, args.confirm)
