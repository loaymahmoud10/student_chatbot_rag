# chatbot.py
from typing import List, Tuple
from engines.base import ChatEngine

class Chatbot:
    def __init__(self, engine: ChatEngine):
        self.engine = engine

    def ask(self, session_id: str, question: str) -> str:
        """
        Ask a question to the underlying engine.
        """
        return self.engine.answer(session_id, question)

    def history(self, session_id: str) -> List[Tuple[str, str]]:
        """
        Retrieve the chat history for a given session.
        """
        return self.engine.get_history(session_id)
