"""Command-line interface for the RAG pipeline."""

from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError
from tqdm import tqdm

from .chunker import Chunker
from .data_models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .pipeline import Pipeline
from .retriever import Retriever


class RagCli:
    """Expose indexing, retrieval, evaluation, and QA commands."""

    @staticmethod
    def index(
        data_dir: str = "data/raw",
        max_chunk_size: int = 2000,
        save_directory: str = "data/processed",
    ) -> None:
        """Ingest files from data_dir and save the BM25 index."""
        if not Path(data_dir).is_dir():
            raise FileNotFoundError(
                f"Data directory not found: {data_dir}"
            )
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be greater than 0")
        if max_chunk_size > 2000:
            raise ValueError("max_chunk_size must not exceed 2000")

        all_chunks: list[tuple[str, MinimalSource]] = []
        overlap = min(50, max(0, max_chunk_size // 4))
        files = sorted(
            path
            for path in Path(data_dir).rglob("*")
            if path.is_file() and path.suffix in {".py", ".md", ".txt"}
        )

        for path in tqdm(files, desc="Chunking files", unit="files"):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            if path.suffix == ".py":
                sources = Chunker.chunk_python(
                    str(path), text, max_chunk_size
                )
            else:
                sources = Chunker.chunk_markdown(
                    str(path), text, max_chunk_size, overlap=overlap
                )

            for source in sources:
                start = source.first_character_index
                end = source.last_character_index
                all_chunks.append((text[start:end], source))

        if not all_chunks:
            print("No chunks created.")
            return
        print(f"{len(all_chunks)} chunks created.")

        retriever = Retriever()
        retriever.index(all_chunks)
        retriever.save(save_directory)
        print(f"Index and sources saved in {save_directory}")

    @staticmethod
    def search(
        query: str,
        index_directory: str = "data/processed",
        k: int = 5,
    ) -> MinimalSearchResults:
        """Retrieve the top-k source locations for a single query."""
        clean_query = str(query).strip()
        if not clean_query:
            raise ValueError("Query must not be empty")
        if k < 0:
            raise ValueError("k must be greater than or equal to 0")
        if k == 0:
            return MinimalSearchResults(
                question_id=str(uuid4()),
                question=clean_query,
                retrieved_sources=[],
            )

        retriever = Retriever()
        retriever.load(index_directory)
        sources = retriever.search(clean_query, k=k)

        return MinimalSearchResults(
            question_id=str(uuid4()),
            question=clean_query,
            retrieved_sources=sources,
        )

    @staticmethod
    def search_dataset(
        dataset_path: str,
        k: int = 10,
        index_directory: str = "data/processed",
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Retrieve top-k sources for every question in a JSON dataset."""
        dataset_file = Path(dataset_path)
        if not dataset_file.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {dataset_path}"
            )
        if k < 0:
            raise ValueError("k must be greater than or equal to 0")
        if not Path(index_directory).is_dir():
            raise FileNotFoundError(
                f"Index directory not found: {index_directory}"
            )

        dataset = RagDataset.model_validate_json(
            dataset_file.read_text(encoding="utf-8")
        )

        retriever = Retriever()
        if k > 0:
            retriever.load(index_directory)

        results: list[MinimalSearchResults] = []
        for item in tqdm(
            dataset.rag_questions,
            desc="Searching questions",
            unit="questions",
        ):
            if k == 0 or not item.question.strip():
                sources: list[MinimalSource] = []
            else:
                sources = retriever.search(query=item.question, k=k)

            results.append(
                MinimalSearchResults(
                    question_id=item.question_id,
                    question=item.question,
                    retrieved_sources=sources,
                )
            )

        output = StudentSearchResults(search_results=results, k=k)
        output_directory = Path(save_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        output_file = output_directory / dataset_file.name
        output_file.write_text(
            output.model_dump_json(indent=2),
            encoding="utf-8",
        )
        print(f"Search results saved to {output_file}")

    @staticmethod
    def answer(
        query: str,
        index_directory: str = "data/processed",
        k: int = 5,
    ) -> str:
        """Answer a single query using retrieved passages and Qwen."""
        results = RagCli.search(
            query=query,
            index_directory=index_directory,
            k=k,
        )
        if not results.retrieved_sources:
            return "No sources were found to answer this question."

        passages = RagCli._read_passages(results.retrieved_sources)
        if not passages:
            return "No sources were found to answer this question."

        tokenizer, model, pipe = Pipeline.init_model()
        prompt = Pipeline.build_prompt(
            tokenizer, model, passages, results.question
        )
        output = pipe(
            prompt,
            max_new_tokens=128,
            do_sample=False,
            return_full_text=False,
            add_special_tokens=False,
        )
        return str(output[0]["generated_text"]).strip()

    @staticmethod
    def answer_dataset(
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate answers for saved search results and write JSON."""
        input_file = Path(student_search_results_path)
        if not input_file.is_file():
            raise FileNotFoundError(
                f"Search results file not found: {input_file}"
            )

        try:
            results = StudentSearchResults.model_validate_json(
                input_file.read_text(encoding="utf-8")
            )
        except (ValidationError, UnicodeDecodeError) as error:
            raise ValueError(
                f"Cannot validate search results: {input_file}: {error}"
            ) from error

        tokenizer, model, pipe = Pipeline.init_model()
        answers = StudentSearchResultsAndAnswer(
            search_results=[],
            k=results.k,
        )

        for search_result in tqdm(
            results.search_results,
            desc="Processing search results",
            unit="answer",
        ):
            passages = RagCli._read_passages(
                search_result.retrieved_sources
            )
            if not passages:
                answer = "No sources were found to answer the question."
            else:
                prompt = Pipeline.build_prompt(
                    tokenizer, model, passages, search_result.question
                )
                output = pipe(
                    prompt,
                    max_new_tokens=128,
                    do_sample=False,
                    return_full_text=False,
                    add_special_tokens=False,
                )
                answer = str(output[0]["generated_text"]).strip()

            answers.search_results.append(
                MinimalAnswer(
                    question_id=search_result.question_id,
                    question=search_result.question,
                    retrieved_sources=search_result.retrieved_sources,
                    answer=answer,
                )
            )

        output_directory = Path(save_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        output_file = output_directory / input_file.name
        output_file.write_text(
            answers.model_dump_json(indent=2),
            encoding="utf-8",
        )
        print(f"Answers saved to {output_file}")

    @staticmethod
    def evaluate(
        student_search_results_path: str,
        dataset_path: str,
        k: int | None = None,
    ) -> None:
        """Measure Recall@k against ground truth using span IoU >= 0.05."""
        results_file = Path(student_search_results_path)
        dataset_file = Path(dataset_path)
        if not results_file.is_file():
            raise FileNotFoundError(
                f"Search results file not found: {results_file}"
            )
        if not dataset_file.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {dataset_file}"
            )

        student = StudentSearchResults.model_validate_json(
            results_file.read_text(encoding="utf-8")
        )
        dataset = RagDataset.model_validate_json(
            dataset_file.read_text(encoding="utf-8")
        )
        by_id = {
            r.question_id: r.retrieved_sources
            for r in student.search_results
        }
        questions = [
            q for q in dataset.rag_questions
            if isinstance(q, AnsweredQuestion) and q.sources
        ]

        cutoffs = [1, 3, 5, 10]
        if k is not None and k not in cutoffs:
            cutoffs.append(k)
            cutoffs.sort()

        for cutoff in cutoffs:
            recalls = [
                sum(
                    any(
                        c.file_path == t.file_path
                        and RagCli._iou(c, t) >= 0.05
                        for c in by_id.get(q.question_id, [])[:cutoff]
                    )
                    for t in q.sources
                )
                / len(q.sources)
                for q in questions
            ]
            mean = sum(recalls) / len(recalls) if recalls else 0.0
            print(f"Recall@{cutoff}: {mean:.3f} ({mean * 100:.1f}%)")

    @staticmethod
    def _read_passages(sources: list[MinimalSource]) -> list[str]:
        """Read source spans from disk into formatted prompt blocks."""
        passages: list[str] = []
        for i, source in enumerate(sources, start=1):
            path = Path(source.file_path)
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            start = source.first_character_index
            end = source.last_character_index
            passages.append(
                f"Source {i} ({source.file_path}):\n{text[start:end]}")
        return passages

    @staticmethod
    def _iou(a: MinimalSource, b: MinimalSource) -> float:
        """Compute character-span intersection-over-union."""
        inter = max(
            0,
            min(a.last_character_index, b.last_character_index)
            - max(a.first_character_index, b.first_character_index),
        )
        union = (
            (a.last_character_index - a.first_character_index)
            + (b.last_character_index - b.first_character_index)
            - inter
        )
        return inter / union if union > 0 else 0.0
