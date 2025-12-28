import whisper
import os
from functools import lru_cache

# @lru_cache, modelin sadece bir kere yüklenmesini sağlar.
@lru_cache(maxsize=1)
def get_model():
    """
    Loads the Whisper model and caches it.
    Using 'base' model as it's a good balance of speed and accuracy.
    """
    print("Loading Whisper model...")
    model = whisper.load_model("base")
    print("Whisper model loaded.")
    return model

def transcribe_audio(audio_path: str) -> dict:
    """
    Transcribes the audio file at the given path using the Whisper model.

    Args:
        audio_path: The file path to the audio file.

    Returns:
        A dictionary containing the transcription result.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found at {audio_path}")

    model = get_model()
    
    print(f"Transcribing audio file: {audio_path}")
    result = model.transcribe(audio_path)
    print("Transcription complete.")
    
    return result
