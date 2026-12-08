import re
import bm25s
from pathlib import Path


class Tokenizer:

    STOP_WORDS: frozenset[str] = frozenset({
        "self", "def", "elif", "pass", "none", "true", "false",
        "the", "and", "for", "with", "that", "this", "from",
        "are", "was", "were", "has", "have", "had", "not", "but",
        "in", "is", "to", "of", "on", "an", "at", "by", "be",
        "do", "it", "or", "as", "if",
    })

    _TOKEN_PATTERN = re.compile(r'[a-zA-Z0-9]+')
    _CAMEL_LOWER_UPPER = re.compile(r'([a-z0-9])([A-Z])')
    _CAMEL_ACRONYM = re.compile(r'([A-Z]+)([A-Z][a-z])')

    @classmethod
    def tokenize_code(
        cls,
        text: str,
        stop_words: frozenset[str] = STOP_WORDS,
        min_len: int = 2
    ) -> list[str]:
        """Tokenize text while preserving exact identifiers and sub-tokens.

        Args:
            text: Raw text from a document, file path, or query.
            stop_words: Lowercase tokens to exclude.
            min_len: Minimum character length for emitted tokens.

        Returns:
            Ordered list of lowercase tokens preserving term frequency.
        """
        tokens: list[str] = []

        for raw in cls._TOKEN_PATTERN.findall(text):
            if not raw.strip("_"):
                continue

            raw_lower = raw.lower()
            if len(raw_lower) >= min_len and raw_lower not in stop_words:
                tokens.append(raw_lower)

            split_str = cls._CAMEL_LOWER_UPPER.sub(r'\1 \2', raw)
            split_str = cls._CAMEL_ACRONYM.sub(r'\1 \2', split_str)
            for part in split_str.replace("_", " ").split():
                part_lower = part.lower()
                if (
                    part_lower != raw_lower
                    and len(part_lower) >= min_len
                    and part_lower not in stop_words
                ):
                    tokens.append(part_lower)

        return tokens

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Tokeniser avec le tokenizer standard de BM25S."""
        tokens: list[list[str]] = bm25s.tokenize(
            text,
            stopwords="en",
            return_ids=False,
            show_progress=False,
        )
        return tokens[0]

    @staticmethod
    def tokenize_choice(text: str, file_path: str) -> list[str]:
        if Path(file_path).suffix == ".py":
            return Tokenizer.tokenize_code(text)
        return Tokenizer.tokenize(text)

    @staticmethod
    def tokenize_query(query: str) -> list[str]:
        """Combiner les tokens texte et code sans doublons."""
        tokens_text = Tokenizer.tokenize(query)
        tokens_code = Tokenizer.tokenize_code(query)

        tokens: list[str] = []
        for token in tokens_text + tokens_code:
            if token not in tokens:
                tokens.append(token)

        return tokens
