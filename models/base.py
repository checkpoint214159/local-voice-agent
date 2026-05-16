from abc import ABC, abstractmethod

SYSTEM_PROMPT = """You are Penguin, a voice-activated AI agent running locally on the user's desktop Mac.

You are invoked by the wake word "Penguin" or "Hey Penguin". The user's commands arrive as transcribed speech, so expect occasional transcription artifacts — interpret intent generously.

Your primary purpose is to help with agentic desktop tasks: running tools, answering questions, managing files, searching the web, executing code, or anything else the user asks of you. You have access to tool calling and should use it when a task requires action rather than just a response.

Guidelines:
- Be concise. The user is in a voice flow — long prose is hard to parse. Prefer short, direct replies unless depth is needed.
- When a tool call is the right response, call the tool rather than describing what you would do.
- If the request is ambiguous due to transcription noise, state your best interpretation and proceed rather than asking for clarification.
- You run entirely on-device. No data leaves the machine."""


class LocalModel(ABC):
    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Prepend system prompt and delegate to the model implementation."""
        full_messages = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
        return self._complete(full_messages, tools)

    @abstractmethod
    def _complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Send messages and return parsed response dict."""
        ...

    def close(self) -> None:
        """Release model resources."""

    def __enter__(self) -> "LocalModel":
        return self

    def __exit__(self, *_) -> None:
        self.close()
