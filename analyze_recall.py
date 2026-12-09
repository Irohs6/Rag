import json
from pathlib import Path


def compute_iou(expected, retrieved):
    if expected["file_path"] != retrieved["file_path"]:
        return 0.0

    start_a = expected["first_character_index"]
    end_a = expected["last_character_index"]

    start_b = retrieved["first_character_index"]
    end_b = retrieved["last_character_index"]

    intersection = max(
        0, min(end_a, end_b) - max(start_a, start_b)
    )

    union = (end_a - start_a) + (end_b - start_b) - intersection

    return intersection / union if union > 0 else 0.0


expected_data = json.loads(
    Path(
        "data/datasets/AnsweredQuestions/dataset_docs_public.json"
    ).read_text()
)

student_data = json.loads(
    Path(
        "data/output/search_results/dataset_docs_public.json"
    ).read_text()
)

student_results = {
    result["question_id"]: result["retrieved_sources"]
    for result in student_data["search_results"]
}

failed = 0
total_recall = 0
k = 5

for question in expected_data["rag_questions"]:
    expected_sources = question["sources"]

    retrieved_sources = student_results.get(
        question["question_id"], []
    )

    found = 0

    for expected in expected_sources:
        if any(
            compute_iou(expected, source) >= 0.05
            for source in retrieved_sources[:k]
        ):
            found += 1

    recall = found / len(expected_sources)
    total_recall += recall

    if recall == 1:
        continue

    failed += 1

    print("=" * 80)
    print(f"QUESTION : {question['question']}")
    print(f"ANSWER   : {question['answer']}")
    print(f"RECALL@{k} : {recall:.1%}")

    print("\nSOURCES ATTENDUES :")

    for expected in expected_sources:
        print(f"\n{expected['file_path']}")
        print(
            f"Position : {expected['first_character_index']}"
            f" -> {expected['last_character_index']}"
        )

        best_rank = None

        for rank, source in enumerate(retrieved_sources, 1):
            if compute_iou(expected, source) >= 0.05:
                best_rank = rank
                break

        if best_rank is not None:
            print(f"Source correcte au rang {best_rank}")
        elif any(
            source["file_path"] == expected["file_path"]
            for source in retrieved_sources
        ):
            print("Bon fichier, mais mauvais passage")
        else:
            print("Fichier absent des résultats")

    print("\nSOURCES TROUVEES :")

    for rank, source in enumerate(retrieved_sources, 1):
        best_iou = max(
            compute_iou(expected, source)
            for expected in expected_sources
        )

        print(f"{rank}. {source['file_path']}")
        print(
            f"   Position : {source['first_character_index']}"
            f" -> {source['last_character_index']}"
        )
        print(f"   IoU : {best_iou:.4f}")

print("=" * 80)
print(f"Questions en echec : {failed}")
print(
    f"Recall@{k} : "
    f"{total_recall / len(expected_data['rag_questions']):.2%}"
)