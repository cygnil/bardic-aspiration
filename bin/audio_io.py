"""Decoding a session recording for the voice and laughter models."""
import subprocess

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path):
    """Decodes a whole recording to 16 kHz mono samples once, so clips can be cut from memory:
    cropping an MP3 clip by clip decodes it from the start each time."""
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                             "-ar", str(SAMPLE_RATE), "-"], capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype="<f4")
