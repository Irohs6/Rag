.PHONY: install run debug clean lint lint-strict \
        index search search_dataset search_dataset_code \
        answer answer_dataset evaluate evaluate_code

MAX_CHUNK_SIZE = 2000
K = 5
DATASET_PATH = data/datasets/UnansweredQuestions/dataset_docs_public.json
DATASET_PATH_CODE = data/datasets/UnansweredQuestions/dataset_code_public.json
SAVE_DIRECTORY = data/output/search_results
STUDENT_SEARCH_RESULTS_PATH = $(SAVE_DIRECTORY)/dataset_docs_public.json
STUDENT_SEARCH_RESULTS_PATH_CODE = $(SAVE_DIRECTORY)/dataset_code_public.json
SAVE_A_DIRECTORY = data/output/search_results_and_answer
REFERENCE_DATASET = data/datasets/AnsweredQuestions/dataset_docs_public.json
REFERENCE_DATASET_CODE = data/datasets/AnsweredQuestions/dataset_code_public.json

run:
	uv run python -m src $(ARGS)

install:
	uv sync

index:
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE)

search:
	uv run python -m src search "$(QUERY)" --k $(K)

search_dataset:
	uv run python -m src search_dataset --dataset_path "$(DATASET_PATH)" --k $(K) --save_directory "$(SAVE_DIRECTORY)"

search_dataset_code:
	uv run python -m src search_dataset --dataset_path "$(DATASET_PATH_CODE)" --k $(K) --save_directory "$(SAVE_DIRECTORY)"


answer:
	uv run python -m src answer "$(QUERY)" --k $(K)

answer_dataset:
	uv run python -m src answer_dataset  --student_search_results_path "$(STUDENT_SEARCH_RESULTS_PATH)" --save_directory "$(SAVE_A_DIRECTORY)"

evaluate:
	uv run python -m src evaluate \
		--student_search_results_path "$(STUDENT_SEARCH_RESULTS_PATH)" \
		--dataset_path "$(REFERENCE_DATASET)"

evaluate_code:
	uv run python -m src evaluate \
		--student_search_results_path "$(STUDENT_SEARCH_RESULTS_PATH_CODE)" \
		--dataset_path "$(REFERENCE_DATASET_CODE)"

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find src -type d -name '__pycache__' -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
