"""Define the Pydantic data formats shared by the RAG commands."""

import uuid
from typing import List

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Describe a file span with an exclusive end character offset."""
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question and its identifier."""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a reference answer and its supporting source spans."""
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Collect answered or unanswered questions for batch processing."""
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Associate a question with its ranked retrieved source spans."""
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Extend a search result with a generated answer."""
    answer: str


class StudentSearchResults(BaseModel):
    """Collect search results and the requested retrieval count."""
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Collect generated answers and the requested retrieval count."""
    search_results: List[MinimalAnswer]
    k: int
