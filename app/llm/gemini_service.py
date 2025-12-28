import os
import google.generativeai as genai
from typing import List, Dict, Any

def get_gemini_api_key():
    return os.environ.get("GEMINI_API_KEY")

class GeminiModel:
    def __init__(self, api_key: str, model_name: str = "gemini-pro"):
        if not api_key:
            raise ValueError("Gemini API key is required.")
        self.api_key = api_key
        self.model_name = model_name
        self._setup_gemini_config()

    def _setup_gemini_config(self):
        genai.configure(api_key=self.api_key)

    def generate_text(self, prompt: str, generation_config: Dict[str, Any] = None) -> str:
        model = genai.GenerativeModel(self.model_name)
        if generation_config:
            response = model.generate_content(prompt, generation_config=generation_config)
        else:
            response = model.generate_content(prompt)
        return response.text

    def generate_text_from_messages(self, messages: List[Dict[str, str]], generation_config: Dict[str, Any] = None) -> str:
        model = genai.GenerativeModel(self.model_name)
        if generation_config:
            response = model.generate_content(messages, generation_config=generation_config)
        else:
            response = model.generate_content(messages)
        return response.text
