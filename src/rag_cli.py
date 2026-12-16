"""Orchestrate corpus indexing, retrieval, generation and evaluation."""

from pathlib import Path
from tqdm import tqdm
from .chunker import Chunker
from .data_models import (
    MinimalAnswer,
    MinimalSource,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer
)
from uuid import uuid4
from .retriever import Retriever
from .pipeline import Pipeline
from .evaluator import Evaluator


class RagCli:
    """Expose the RAG workflow through Python Fire commands."""

    def __init__(self) -> None:
        """Initialize the command interface with an empty retriever."""
        self.retriever = Retriever()

    def index(
        self,
        data_dir: str = "data/raw",
        max_chunk_size: int = 2000,
        save_directory: str = "data/processed"
    ) -> None:
        """Build and save a BM25 index from the source corpus.

        Args:
            data_dir: Directory containing the source files.
            max_chunk_size: Maximum source length in characters (1 to 2000).
            save_directory: Directory where the index is saved.
        """

        if not Path(data_dir).is_dir():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        if type(max_chunk_size) is not int:
            raise TypeError("max_chunk_size must be an integer")

        if not 1 <= max_chunk_size <= 2000:
            raise ValueError("max_chunk size must be between 1 and 2000")

        all_chunks: list[tuple[str, MinimalSource]] = []

        files = [
            path
            for path in Path(data_dir).rglob("*")
            if path.is_file() and path.suffix in {".py", ".md", ".txt"}
        ]

        for path in tqdm(files, desc="Chunking files", unit="files"):
            text = path.read_text(encoding="utf-8")

            if path.suffix == ".py":
                chunks = Chunker.chunk_python(
                    str(path), text, max_chunk_size
                )
            else:
                chunks = Chunker.chunk_markdown(
                    str(path), text, max_chunk_size
                )

            all_chunks.extend(chunks)

        if not all_chunks:
            raise ValueError("No chunks were created. Check the input files.")

        print(f"{len(all_chunks)} chunks created.")

        self.retriever.index(all_chunks)
        self.retriever.save(save_directory)

        print(f"Index and sources saved in {save_directory}")

    def search(
        self,
        query: str,
        index_directory: str = "data/processed",
        k: int = 5,
    ) -> MinimalSearchResults:
        """Retrieve ranked sources for an individual question.

        Args:
            query: The question to search for.
            index_directory: Directory containing the saved index.
            k: Maximum number of sources to retrieve.

        Returns:
            Query and retrieved sources with a generated identifier.
        """
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        if query.strip() == "":
            raise ValueError("Query must not be empty")
        if type(k) is not int:
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be greater than 0")
        self.retriever.load(index_directory)

        sources = self.retriever.search(query, k=k)

        return MinimalSearchResults(
            question_id=str(uuid4()),
            question=query,
            retrieved_sources=sources,
        )

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        index_directory: str = "data/processed",
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Retrieve sources for all questions and save results as JSON.

        Args:
            dataset_path: Path to the question dataset.
            k: Maximum number of sources per question.
            index_directory: Directory containing the saved index.
            save_directory: Directory for generated search results.
        """
        if not Path(dataset_path).is_file():
            raise ValueError(f"Dataset file not found: {dataset_path}")

        if type(k) is not int:
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be greater than 0")

        if not Path(index_directory).is_dir():
            raise ValueError(f"Index directory not found: {index_directory}")
        # Charger le dataset contenant les questions RAG.
        dataset_file = Path(dataset_path)
        dataset = RagDataset.model_validate_json(
            dataset_file.read_text(encoding="utf-8")
        )

        if not dataset.rag_questions:
            raise ValueError("No questions found in the dataset.")

        for question in dataset.rag_questions:
            if not question.question.strip():
                raise ValueError(
                    f"Empty question found in dataset: {question.question_id}"
                )
        self.retriever.load(index_directory)
        results: list[MinimalSearchResults] = []

        for question in tqdm(
            dataset.rag_questions,
            desc="Searching questions",
            unit="questions",
        ):
            sources = self.retriever.search(
                query=question.question,
                k=k,
            )

            results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=sources,
                )
            )

        # Regrouper tous les résultats dans le format attendu.
        output = StudentSearchResults(
            search_results=results,
            k=k,
        )

        # Enregistrer sous le même nom que le dataset d'entrée.
        output_directory = Path(save_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        output_file = output_directory / dataset_file.name
        output_file.write_text(
            output.model_dump_json(indent=2),
            encoding="utf-8",
        )

        print(f"Search results saved to {output_file}")

    def answer(
        self,
        query: str,
        index_directory: str = "data/processed",
        k: int = 5,
    ) -> str:
        """Retrieve evidence and generate an answer for one question.

        Args:
            query: The question to answer.
            index_directory: Directory containing the saved index.
            k: Maximum number of sources to retrieve.

        Returns:
            Generated answer or a message indicating missing sources.
        """
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        if not query.strip():
            raise ValueError("Query must not be empty.")

        if type(k) is not int:
            raise TypeError("k must be an integer")

        if k <= 0:
            raise ValueError("k must be greater than 0.")

        self.retriever.load(index_directory)

        sources = self.retriever.search(query, k=k)

        if not sources:
            return "No sources were found to answer the question."

        generator = Pipeline()

        print("Generating answer...", flush=True)

        answer = generator.generate_answer(query, sources)

        return answer

    @staticmethod
    def answer_dataset(
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate answers from saved retrieval results and write JSON.

        Args:
            student_search_results_path: Path to saved search results.
            save_directory: Directory for generated answers.
        """
        input_file = Path(student_search_results_path)

        results = StudentSearchResults.model_validate_json(
            input_file.read_text(encoding="utf-8")
        )
        if results.k < 1:
            raise ValueError("k must be greater than 0.")
        if not results.search_results:
            raise ValueError("No search results available.")
        for result in results.search_results:
            if not result.question.strip():
                raise ValueError(
                    f"Empty question: {result.question_id}"
                )

        generator = Pipeline()

        answers = StudentSearchResultsAndAnswer(
            search_results=[],
            k=results.k,
        )
        output_directory = Path(save_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        output_file = output_directory / input_file.name
        temp_file = output_file.with_suffix(".tmp")

        for search_result in tqdm(
            results.search_results,
            desc="Processing search results",
            unit="answer",
            colour="cyan",
            dynamic_ncols=True,
            mininterval=0.5,
            leave=True,
        ):

            answer = generator.generate_answer(
                search_result.question,
                search_result.retrieved_sources,
            )

            answers.search_results.append(
                MinimalAnswer(
                    question_id=search_result.question_id,
                    question=search_result.question,
                    retrieved_sources=search_result.retrieved_sources,
                    answer=answer,
                )
            )

            temp_file.write_text(
                answers.model_dump_json(indent=2),
                encoding="utf-8",
            )

            temp_file.replace(output_file)

        print(f"Answers saved to {output_file}")

    @staticmethod
    def evaluate(
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Print mean recall scores against the reference dataset.

        Args:
            student_search_results_path: Path to saved search results.
            dataset_path: Path to the answered reference dataset.
        """
        results = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text(encoding="utf-8")
        )

        dataset = RagDataset.model_validate_json(
            Path(dataset_path).read_text(encoding="utf-8")
        )

        scores = Evaluator.evaluate(dataset, results)

        for metric, score in scores.items():
            print(f"{metric}: {score:.3f} ({score:.1%})")
