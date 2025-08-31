# chat_adapter.py
from __future__ import annotations
from typing import List, Dict, Any, Optional

class ChatAdapter:
    def chat(self, system: str, messages: List[Dict[str, str]]) -> str:
        raise NotImplementedError

# ---- OpenAI example (GPT-4o-mini or similar) ----
# pip install openai>=1.40
class OpenAIAdapter(ChatAdapter):
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def chat(self, system: str, messages: List[Dict[str, str]]) -> str:
        # messages = [{"role":"system","content":system}, {"role":"user","content":"..."}...]
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()

# ---- Anthropic example (Claude 3.x) ----
# pip install anthropic
class AnthropicAdapter(ChatAdapter):
    def __init__(self, model: str = "claude-3-5-sonnet-20240620", api_key: Optional[str] = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def chat(self, system: str, messages: List[Dict[str, str]]) -> str:
        # Convert to Anthropic format (system separate, user/assistant turns)
        conv = []
        for m in messages:
            if m["role"] == "user":
                conv.append({"role":"user","content": m["content"]})
            elif m["role"] == "assistant":
                conv.append({"role":"assistant","content": m["content"]})
        msg = self.client.messages.create(
            model=self.model,
            system=system,
            messages=conv,
            max_tokens=400,
            temperature=0.2,
        )
        return msg.content[0].text.strip()
