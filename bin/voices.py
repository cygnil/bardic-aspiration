"""Voice samples and voice matching for extract_samples.py and match_speakers.py: choosing clips that
hold one clear voice, and matching a session's speakers to the campaign's known voices."""
import json
import os

import numpy as np

EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
UNKNOWN = {"", "UNKNOWN_SPEAKER", None}


def _times(line):
    metrics = line.get("transcription_metrics", {})
    return float(metrics.get("start", line.get("start", 0.0))), float(metrics.get("end", line.get("end", 0.0)))


def clean_clips(transcript, min_seconds=2.0, max_seconds=8.0, min_confidence=0.7, gap=0.3):
    """Transcript lines that make good voice samples, as {speaker: [(start, end), ...]}, best first.
    A good line is min_seconds to max_seconds long, aligned with at least min_confidence, and has no
    other speaker's line within `gap` seconds of it, so the clip holds a single voice. Lines under a
    second or two say too little about a voice; long ones are more likely to hide a second speaker.
    Best means highest alignment confidence, then longest."""
    lines = sorted(((*_times(line), line) for line in transcript), key=lambda item: item[0])
    clips = {}
    for index, (start, end, line) in enumerate(lines):
        speaker = line.get("speaker")
        confidence = line.get("transcription_metrics", {}).get("confidence", 0.0)
        if speaker in UNKNOWN or not min_seconds <= end - start <= max_seconds or confidence < min_confidence:
            continue
        crowded = False
        for other in range(index - 1, -1, -1):      # earlier lines, which can run long
            other_start, other_end, other_line = lines[other]
            if other_start < start - 60:
                break
            if other_line.get("speaker") != speaker and other_end > start - gap:
                crowded = True
                break
        for other in range(index + 1, len(lines)):
            other_start, _, other_line = lines[other]
            if other_start >= end + gap:
                break
            if other_line.get("speaker") != speaker:
                crowded = True
                break
        if not crowded:
            clips.setdefault(speaker, []).append((confidence, end - start, start, end))
    return {speaker: [(start, end) for _, _, start, end in sorted(found, reverse=True)]
            for speaker, found in clips.items()}


def voice_clips(transcript, total_seconds=30.0, min_confidence=0.7):
    """About total_seconds of the best clips for each speaker, from clean_clips, in time order. A
    speaker with no clean clips falls back to their longest lines of at least a second, at any
    confidence and cut to 8 s."""
    strict = clean_clips(transcript, min_confidence=min_confidence)
    relaxed = clean_clips(transcript, min_seconds=1.0, max_seconds=float("inf"), min_confidence=0.0, gap=0.0)
    chosen = {}
    for speaker in set(strict) | set(relaxed):
        candidates = strict.get(speaker) or sorted(relaxed[speaker], key=lambda clip: clip[0] - clip[1])
        picked, length = [], 0.0
        for start, end in candidates:
            if length >= total_seconds:
                break
            end = min(end, start + 8.0)
            picked.append((start, end))
            length += end - start
        chosen[speaker] = sorted(picked)
    return chosen


def speech_seconds(transcript):
    """Seconds of transcript per speaker."""
    totals = {}
    for line in transcript:
        start, end = _times(line)
        totals[line.get("speaker")] = totals.get(line.get("speaker"), 0.0) + max(0.0, end - start)
    return totals


def unit(vector):
    """The vector scaled to length 1, or None for an empty or all-zero vector."""
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=float).ravel()
    norm = np.linalg.norm(vector)
    return vector / norm if vector.size and np.isfinite(norm) and norm > 0 else None


def centroid(vectors, weights=None):
    """The average direction of the vectors, each scaled to length 1 first so a loud or long sample
    doesn't dominate (unless weighted), or None when there are none."""
    vectors = list(vectors)
    weights = [1.0] * len(vectors) if weights is None else list(weights)
    pairs = [(unit(vector), float(weight)) for vector, weight in zip(vectors, weights)]
    pairs = [(vector, weight) for vector, weight in pairs if vector is not None and weight > 0]
    if not pairs:
        return None
    return unit(sum(vector * weight for vector, weight in pairs))


def match_voice(vector, voices, threshold=0.55, margin=0.1):
    """Matches a speaker's embedding against known voices ({name: vector}) by cosine similarity.
    Returns (name, scores), where scores lists (similarity, name) best first. name is None unless
    the best similarity reaches `threshold` and beats the runner-up by at least `margin`: two
    voices that score alike are a guess, not a match."""
    vector = unit(vector)
    scores = sorted(((float(np.dot(vector, unit(known))), name) for name, known in voices.items()
                     if vector is not None and unit(known) is not None), reverse=True)
    if not scores or scores[0][0] < threshold:
        return None, scores
    if len(scores) > 1 and scores[0][0] - scores[1][0] < margin:
        return None, scores
    return scores[0][1], scores


def learned_voices_path(campaign_dir):
    return os.path.join(campaign_dir, "reference_audio", "voices.json")


def load_learned_voices(campaign_dir):
    """Voices saved from confirmed sessions: {name: {session: vector}}."""
    try:
        with open(learned_voices_path(campaign_dir), "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    if data.get("model", EMBEDDING_MODEL) != EMBEDDING_MODEL:
        return {}
    return data.get("voices", {})


def learn_voices(campaign_dir, session, session_voices, identities, seconds):
    """Saves this session's voice for each identified speaker into reference_audio/voices.json,
    replacing what an earlier confirmation of the same session saved. When several speaker labels
    map to one person, their voices are averaged, weighted by how long each spoke. Returns the
    names saved."""
    learned = load_learned_voices(campaign_dir)
    grouped = {}
    for tag, name in identities.items():
        if name and name != tag and tag in session_voices and unit(session_voices[tag]) is not None:
            grouped.setdefault(name, []).append(tag)
    for name, tags in grouped.items():
        voice = centroid([session_voices[tag] for tag in tags], [max(seconds.get(tag, 0.0), 1.0) for tag in tags])
        learned.setdefault(name, {})[str(session)] = [round(float(value), 6) for value in voice]
    os.makedirs(os.path.dirname(learned_voices_path(campaign_dir)), exist_ok=True)
    with open(learned_voices_path(campaign_dir), "w", encoding="utf-8") as handle:
        json.dump({"model": EMBEDDING_MODEL, "voices": learned}, handle)
    return sorted(grouped)


def known_voices(reference_vectors, learned):
    """One voice per person: the average of their reference recording (if any) and every confirmed
    session's voice, each counting once."""
    names = set(reference_vectors) | set(learned)
    voices = {}
    for name in names:
        vectors = ([reference_vectors[name]] if name in reference_vectors else []) + list(learned.get(name, {}).values())
        voice = centroid(vectors)
        if voice is not None:
            voices[name] = voice
    return voices
