# engines/rag_engine.py
from typing import List, Tuple
from engines.base import ChatEngine
from rag.pipeline import get_rag_chain

class RagEngine(ChatEngine):
    def __init__(self):
        # History store will be set when get_rag_chain is called
        self.chain_store_map = {}  # session_id -> (chain, history_store)

    def answer(self, session_id: str, question: str) -> str:
        # Get or create RAG chain for this session
        if session_id not in self.chain_store_map:
            chain, history_store = get_rag_chain(session_id)
            self.chain_store_map[session_id] = (chain, history_store)
        else:
            chain, history_store = self.chain_store_map[session_id]

        # Run the chain
        result = chain({"question": question})
        return result["answer"]

    def get_history(self, session_id: str) -> List[Tuple[str, str]]:
        if session_id not in self.chain_store_map:
            return []

        _, history_store = self.chain_store_map[session_id]
        history = history_store.get(session_id)
        if not history:
            return []

        return [
            ("user", m.content) if m.type == "human" else ("assistant", m.content)
            for m in history.messages
        ]
