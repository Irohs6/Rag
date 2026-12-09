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

    @staticmethod
    def _compute_iou(
        first: MinimalSource,
        second: MinimalSource,
    ) -> float:
        if first.file_path != second.file_path:
            return 0.0

        intersection = max(
            0,
            min(
                first.last_character_index,
                second.last_character_index,
            ) - max(
                first.first_character_index,
                second.first_character_index,
            ),
        )

        union = (
            first.last_character_index
            - first.first_character_index
            + second.last_character_index
            - second.first_character_index
            - intersection
        )

        return intersection / union if union > 0 else 0.0

    def index(
        self,
        chunks: list[tuple[str, MinimalSource]],
    ) -> None:
        """Tokenize chunks and build their BM25 index."""
        if not chunks:
            raise ValueError("Not enough chunks to index.")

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

        bm25_index = bm25s.BM25(method="lucene", b=0.5, k1=1.5)
        bm25_index.index(token_chunks)

        self.bm25_index = bm25_index
        self.sources = [source for _, source in chunks]

    def save(self, directory: str) -> None:
        """Save the BM25 index and its ordered source locations."""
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
        """Load a saved BM25 index and validate its source locations."""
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
        """Return the source locations of the top-k matching chunks."""
        if self.bm25_index is None:
            raise ValueError("No index available for search.")

        if k <= 0:
            raise ValueError("k must be greater than 0.")

        if not query.strip():
            raise ValueError("Query must not be empty.")

        tokens = Tokenizer.tokenize_query(query)

        if not tokens:
            return []

        indices, _ = self.bm25_index.retrieve(
            [tokens],
            k=min(k * 3, len(self.sources)),
        )

        results: list[MinimalSource] = []

        for chunk_index in indices[0]:
            source = self.sources[int(chunk_index)]

            if any(
                self._compute_iou(source, selected) >= 0.1
                for selected in results
            ):
                continue
            results.append(source)

            if len(results) >= k:
                break

        return results
