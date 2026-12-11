"""Measure retrieval quality against reference source spans."""

from .data_models import (
    MinimalSource,
    AnsweredQuestion,
    RagDataset,
    StudentSearchResults,
)


class Evaluator:
    """Calculate source overlap and mean recall at several cutoffs."""

    @staticmethod
    def overlap_ratio(
        first: MinimalSource,
        second: MinimalSource,
    ) -> float:
        """Calculate the intersection-over-union of two source spans.

        Args:
            first: First source location.
            second: Second source location.

        Returns:
            Overlap ratio, or zero for different files or empty unions.
        """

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

    @staticmethod
    def recall_at_k(
        expected: list[MinimalSource],
        retrieved: list[MinimalSource],
        k: int,
    ) -> float:
        """Measure the share of reference sources found in the top k results.

        Args:
            expected: Reference source locations for the question.
            retrieved: Retrieved source locations in ranked order.
            k: Number of leading results to consider.

        Returns:
            Fraction of references matched at an IoU of at least 0.05.
        """
        if not expected:
            return 0.0

        found = 0

        for source in expected:
            if any(
                Evaluator.overlap_ratio(source, candidate) >= 0.05
                for candidate in retrieved[:k]
            ):
                found += 1

        return found / len(expected)

    @staticmethod
    def evaluate(
        dataset: RagDataset,
        results: StudentSearchResults,
    ) -> dict[str, float]:
        """Average recall over questions with reference sources.

        Args:
            dataset: Reference questions and sources.
            results: Student results matched by question identifier.

        Returns:
            Mean recall values at cutoffs 1, 3, 5 and 10.
        """
        expected_questions = {
            question.question_id: question
            for question in dataset.rag_questions
            if isinstance(question, AnsweredQuestion)
            and question.sources
        }

        retrieved_questions = {
            result.question_id: result.retrieved_sources
            for result in results.search_results
        }

        if not expected_questions:
            raise ValueError("No reference sources available.")

        scores: dict[str, float] = {}

        for k in (1, 3, 5, 10):
            total = 0.0

            for question_id, question in expected_questions.items():
                total += Evaluator.recall_at_k(
                    question.sources,
                    retrieved_questions.get(question_id, []),
                    k,
                )

            scores[f"recall@{k}"] = total / len(expected_questions)

        return scores
