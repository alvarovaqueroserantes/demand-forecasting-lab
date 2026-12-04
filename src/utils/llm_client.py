import ollama
import logging
import json
from typing import Optional, Any, Dict

class LLMClient:
    def __init__(self, model_name: str = "qwen2.5:7b", max_retries: int = 2):
        self.model_name = model_name
        self.max_retries = max_retries

    def generate_response(self, prompt: str) -> Optional[str]:
        try:
            logging.info(f"Sending prompt to Ollama ({self.model_name})...")
            response = ollama.chat(model=self.model_name, messages=[{'role': 'user', 'content': prompt}])
            return response['message']['content']
        except Exception as e:
            logging.error(f"Error generating response from Ollama: {e}")
            return None

    def generate_json(self, prompt: str) -> Optional[Dict[str, Any]]:
        """
        Forces JSON output with retries.
        """
        for attempt in range(self.max_retries + 1):
            text = self.generate_response(prompt)
            if not text:
                continue
            try:
                # extract first JSON object
                start = text.find("{")
                end = text.rfind("}")
                if start >= 0 and end > start:
                    obj = json.loads(text[start:end+1])
                    return obj
            except Exception:
                pass

            # Retry with stronger instruction
            prompt = (
                "RETURN ONLY VALID JSON. DO NOT ADD MARKDOWN. DO NOT ADD TEXT.\n\n"
                + prompt
            )
        return None
