"""Domain-Specific RAG Retriever for IELTS Speaking Assessment.
Retrieves relevant Cambridge rubrics, C1/C2 collocations, and Band 9 structures
to ground LLM feedback in official assessment criteria.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

KB_DIR = Path(__file__).resolve().parent / "knowledge_base"


class IELTSRagRetriever:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.kb_dir = kb_dir
        self.rubrics: Dict[str, Dict[str, str]] = {}
        self.collocations: Dict[str, Any] = {}
        self.model_answers: Dict[str, Any] = {}
        self._load_knowledge_base()

    def _load_knowledge_base(self):
        rubrics_file = self.kb_dir / "cambridge_rubrics.json"
        if rubrics_file.is_file():
            try:
                self.rubrics = json.loads(rubrics_file.read_text(encoding="utf-8"))
            except Exception:
                self.rubrics = {}

        colloc_file = self.kb_dir / "c1_c2_collocations.json"
        if colloc_file.is_file():
            try:
                self.collocations = json.loads(colloc_file.read_text(encoding="utf-8"))
            except Exception:
                self.collocations = {}

        models_file = self.kb_dir / "band9_model_answers.json"
        if models_file.is_file():
            try:
                self.model_answers = json.loads(models_file.read_text(encoding="utf-8"))
            except Exception:
                self.model_answers = {}

    def _score_topic(self, text: str, keywords: List[str]) -> float:
        """Calculate relevance score between candidate text and a topic keyword set."""
        words = set(re.findall(r"\b[a-z]{3,}\b", text.lower()))
        if not words:
            return 0.0
        matches = sum(1 for kw in keywords if kw.lower() in words or any(w.startswith(kw[:4]) for w in words))
        return matches / math.sqrt(len(keywords) + len(words))

    def detect_topic(self, text: str, hint_topic: Optional[str] = None) -> str:
        """Identify the best matching topic from candidate speech."""
        combined_text = f"{hint_topic or ''} {text}".lower()
        best_topic = "home_city"
        best_score = -1.0

        for topic_key, data in self.collocations.items():
            keywords = data.get("keywords", [])
            score = self._score_topic(combined_text, keywords)
            if hint_topic and hint_topic.lower() in topic_key:
                score += 0.5
            if score > best_score:
                best_score = score
                best_topic = topic_key

        return best_topic

    def retrieve_collocations(self, text: str, topic: Optional[str] = None, top_k: int = 3) -> List[Dict[str, str]]:
        """Retrieve C1/C2 collocations matching the candidate's topic."""
        active_topic = topic or self.detect_topic(text)
        topic_data = self.collocations.get(active_topic) or self.collocations.get("home_city", {})
        collocs = topic_data.get("collocations", [])
        return collocs[:top_k]

    def retrieve_rubrics(self, target_band: str = "band_7") -> Dict[str, str]:
        """Retrieve Cambridge rubric criteria for target band score."""
        result = {}
        for criterion, bands in self.rubrics.items():
            if target_band in bands:
                result[criterion] = bands[target_band]
        return result

    def get_grounding_context(
        self,
        candidate_text: str,
        hint_topic: Optional[str] = None,
        target_band: str = "band_7"
    ) -> Dict[str, Any]:
        """Produce full structured RAG context for LLM grounding."""
        detected_topic = self.detect_topic(candidate_text, hint_topic)
        collocs = self.retrieve_collocations(candidate_text, detected_topic, top_k=3)
        rubrics = self.retrieve_rubrics(target_band)

        topic_data = self.collocations.get(detected_topic, {})
        sample_grammar = (topic_data.get("grammar_structures") or [""])[0]

        return {
            "topic": detected_topic,
            "collocations": collocs,
            "grammar_structure": sample_grammar,
            "rubrics": rubrics
        }

    def format_prompt_block(
        self,
        candidate_text: str,
        hint_topic: Optional[str] = None,
        target_band: str = "band_7"
    ) -> str:
        """Format an injection block for the LLM system prompt."""
        ctx = self.get_grounding_context(candidate_text, hint_topic, target_band)
        topic_name = ctx["topic"].replace("_", " ").title()

        colloc_lines = [
            f"- «{c['phrase']}» ({c['meaning']}) — рекомендуй вместо «{c['upgrade_from']}»"
            for c in ctx["collocations"]
        ]
        colloc_str = "\n".join(colloc_lines) if colloc_lines else "None"

        lr_rubric = ctx["rubrics"].get("lexical_resource", "")
        fc_rubric = ctx["rubrics"].get("fluency_and_coherence", "")

        return f"""
[RAG Knowledge Grounding - Topic: {topic_name}]
Recommended Band 7-8 Collocations to teach the student:
{colloc_str}

Cambridge Rubric Targets ({target_band.replace('_', ' ').title()}):
- Lexical Resource: {lr_rubric}
- Fluency & Coherence: {fc_rubric}
Model Structure: {ctx['grammar_structure']}
"""


# Global singleton instance
_RETRIEVER = None


def get_retriever() -> IELTSRagRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = IELTSRagRetriever()
    return _RETRIEVER
