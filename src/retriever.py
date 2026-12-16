"""Build, persist and query a BM25 index with source locations."""

import json
from pathlib import Path

import bm25s
from tqdm import tqdm

from .data_models import MinimalSource
from .tokenizer import Tokenizer


class Retriever:
    """Build, persist and search a BM25 index with its source locations."""

    def __init__(self) -> None:
        """Initialize an empty retriever."""
        self.bm25_index: bm25s.BM25 | None = None
        self.sources: list[MinimalSource] = []

    def index(
        self,
        chunks: list[tuple[str, MinimalSource]],
    ) -> None:
        """Tokenize passages and build their metadata-enriched BM25 index.

        Args:
            chunks: Passage text paired with original source locations.
        """

        token_chunks: list[list[str]] = []

        for passage, source in tqdm(
            chunks,
            desc="Tokenizing chunks",
            unit="chunk",
        ):
            tokens = Tokenizer.tokenize(passage)
            path = Path(source.file_path)

            path_tokens = Tokenizer.tokenize(str(path.parent))
            filename_tokens = Tokenizer.tokenize(path.stem)

            tokens.extend(path_tokens)
            tokens.extend(filename_tokens * 10)
            token_chunks.append(tokens)

        if not any(token_chunks):
            raise ValueError("No tokens to index after tokenization.")

        bm25_index = bm25s.BM25(b=0.5)
        bm25_index.index(token_chunks)

        self.bm25_index = bm25_index
        self.sources = [source for _, source in chunks]

    def save(self, directory: str) -> None:
        """Save the BM25 index and its ordered source locations.

        Args:
            directory: Destination for index and source metadata.
        """
        if self.bm25_index is None:
            raise ValueError("No index to save.")

        output_directory = Path(directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        self.bm25_index.save(str(output_directory / "bm25"))

        sources_data = [
            source.model_dump()
            for source in self.sources
        ]

        sources_file = output_directory / "sources.json"
        sources_file.write_text(
            json.dumps(sources_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, directory: str) -> None:
        """Load a saved BM25 index and validate its source locations.

        Args:
            directory: Directory containing the index and source metadata.
        """
        index_directory = Path(directory)
        sources_file = index_directory / "sources.json"

        sources_data = json.loads(
            sources_file.read_text(encoding="utf-8")
        )

        if not isinstance(sources_data, list) or not sources_data:
            raise ValueError("Invalid or empty sources list.")

        sources = [
            MinimalSource.model_validate(source)
            for source in sources_data
        ]

        bm25_index = bm25s.BM25.load(
            str(index_directory / "bm25"),
            load_corpus=False,
        )

        self.bm25_index = bm25_index
        self.sources = sources

    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[MinimalSource]:
        """Return the source locations of the top-k matching chunks.

        Args:
            query: The question to search for.
            k: Maximum number of sources to retrieve.

        Returns:
            Source locations in descending retrieval rank.
        """
        if self.bm25_index is None:
            raise ValueError("No index available for search.")

        tokens = Tokenizer.tokenize_query(query)

        if not tokens:
            return []

        indices, scores = self.bm25_index.retrieve(
            [tokens],
            k=min(k, len(self.sources)),
        )

        return [
                self.sources[int(index)]
                for index, score in zip(indices[0], scores[0])
                if score > 0
            ]
