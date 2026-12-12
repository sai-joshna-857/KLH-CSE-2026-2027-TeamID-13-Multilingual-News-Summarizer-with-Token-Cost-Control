import time
from abc import ABC, abstractmethod
from google import genai
from google.genai import errors
import requests

# Common interface
class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt):
        pass

# Gemini cloud provider
class GeminiProvider(LLMProvider):
    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)
        self.models = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"]

    def generate(self, prompt):
        last_error = None
        for model_name in self.models:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response.text
            except errors.APIError as e:
                last_error = e
                if e.code in (404, 429, 503):
                    print(f"[{model_name}] Busy/Quota ({e.code}), trying next model...")
                    time.sleep(1)
                else:
                    raise
        raise last_error

# Ollama local provider
class OllamaProvider(LLMProvider):
    def __init__(self, model="llama3.2:1b"):
        self.model = model
        self.url = "http://localhost:11434/api/generate"

    def generate(self, prompt):
        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 150}
            },
            timeout=300
        )
        response.raise_for_status()
        return response.json()["response"]

# Common client
class LLMClient:
    def __init__(self, provider):
        self.provider = provider

    def generate(self, prompt):
        return self.provider.generate(prompt)