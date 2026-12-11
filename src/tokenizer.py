"""Tokenize corpus passages and queries for lexical retrieval."""

import re


class Tokenizer:
    """Extract lexical tokens while retaining technical identifiers."""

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
    def tokenize(
        cls,
        text: str,
        stop_words: frozenset[str] = STOP_WORDS,
        min_len: int = 3
    ) -> list[str]:
        """Tokenize text while preserving full CamelCase and sub-tokens.

        Args:
            text: Raw text from a document, file path or query.
            stop_words: Lowercase tokens to exclude.
            min_len: Minimum character length for emitted tokens.

        Returns:
            Ordered lowercase tokens preserving term frequency.
        """
        tokens: list[str] = []

        for raw in cls._TOKEN_PATTERN.findall(text):

            raw_lower = raw.lower()
            if len(raw_lower) >= min_len and raw_lower not in stop_words:
                tokens.append(raw_lower)

            split_str = cls._CAMEL_LOWER_UPPER.sub(r'\1 \2', raw)
            split_str = cls._CAMEL_ACRONYM.sub(r'\1 \2', split_str)
            for part in split_str.split():
                part_lower = part.lower()
                if (
                    part_lower != raw_lower
                    and len(part_lower) >= min_len
                    and part_lower not in stop_words
                ):
                    tokens.append(part_lower)

        return tokens

    @classmethod
    def tokenize_query(cls, query: str) -> list[str]:
        """Tokenize a search query using the indexing rules.

        Args:
            query: User or dataset search query.

        Returns:
            Deduplicated lowercase query tokens.
        """
        return list(dict.fromkeys(cls.tokenize(query)))
