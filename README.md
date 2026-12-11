*This project has been created as part of the 42 curriculum by gacattan.*

# RAG against the machine

## Description

A CPU-only Retrieval-Augmented Generation (RAG) system for answering questions about the supplied vLLM 0.10.1 repository. It indexes Python source code and documentation, retrieves relevant source spans using BM25, and passes the original passages to Qwen/Qwen3-0.6B to generate grounded answers.

The implementation favors a simple lexical retrieval pipeline over embeddings, vector databases and additional reranking.

## Instructions

### Installation

The project uses Python, uv and the dependencies declared in `pyproject.toml` and `uv.lock`.

```sh
make install
```

Place the supplied corpus and datasets in their original locations:

- `data/raw/vllm-0.10.1/`
- `data/datasets/UnansweredQuestions/`
- `data/datasets/AnsweredQuestions/`

See [resource placement](docs/RESOURCES.md). Run commands from the repository root to preserve the expected source paths. The first answer-generation command may need network access to download the model if it is not already cached.

### Index and retrieve

```sh
make index
make search QUERY="How is LoRA configured?" K=5
make search_dataset K=10
make search_dataset_code K=10
```

The Makefile defaults to saving batch search results in `data/output/search_results/UnansweredQuestions/`. The CLI also supports custom locations:

```sh
uv run python -m src index --data_dir data/raw --max_chunk_size 2000 --save_directory data/processed
uv run python -m src search "How is LoRA configured?" --k 5
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 --save_directory data/output/search_results
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 --save_directory data/output/search_results
```

### Generate answers

```sh
uv run python -m src answer "How is LoRA configured?" --k 5
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer
```

### Evaluate retrieval and check code quality

Run the supplied platform-specific moulinette externally, using the corresponding answered dataset as ground truth. For example, with the Ubuntu executable placed in `moulinette/`:

```sh
./moulinette/moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000

./moulinette/moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 --max_context_length 2000

make lint
```

The application does not invoke or import the moulinette. The standalone development `evaluate` CLI command described in the subject is not implemented in the current version; the commands above use the official evaluator directly.

## System architecture

```text
Corpus (.py, .md, .txt)
         |
      Chunker
         |
      Tokenizer + file path metadata
         |
      Retriever (BM25)
         |
      Persistent index + ordered source locations
         |
Question -> query tokenization -> top-k source spans
         |
Original passages + question
         |
Qwen/Qwen3-0.6B (CPU)
         |
Answer / JSON dataset
```

| Component | Responsibility |
| --- | --- |
| `RagCli` | Python Fire commands, input validation, corpus traversal, batch processing and answer generation orchestration. |
| `Chunker` | Structural text and Python chunking with original character offsets. |
| `Tokenizer` | Lexical tokenization, identifier splitting and stop-word filtering. |
| `Retriever` | BM25 indexing, persistence, loading and ranked retrieval. |
| `Pipeline` | Local model and model-tokenizer initialization. |
| `data_models.py` | Pydantic models for questions, source spans, search results and answers. |

The BM25 index is saved in `data/processed/bm25/`, alongside `sources.json`. The source list has the same order as the indexed chunks, allowing retrieved document IDs to map back to their file paths and character offsets. Batch search loads the index once for all questions.

## Chunking strategy

The maximum source span defaults to 2,000 characters and is configurable from 1 to 2,000.

- **Python:** use the abstract syntax tree (AST) to find top-level functions, asynchronous functions and classes, including decorators. Split oversized blocks at the last available newline, falling back to the character limit when necessary. Add the enclosing class name to indexed passages from classes.
- **Markdown and plain text:** prefer paragraph boundaries (double newlines), falling back to the character limit. Keep a 65-word overlap when the current passage contains more than 65 whitespace-delimited words. For Markdown, prepend the active heading hierarchy to the indexed passage.

Heading and class-name enrichment affects indexing only. Returned source coordinates always refer to the original text, with an exclusive end character index. Python offsets are calculated from line lengths rather than the AST's UTF-8 byte column offsets.

## Retrieval method

BM25S implements lexical ranking based on term frequency, inverse document frequency and document-length normalization.

The custom tokenizer extracts ASCII alphanumeric tokens, converts them to lowercase, removes the configured stop words, and retains tokens of at least three characters. It preserves complete CamelCase identifiers as well as their eligible sub-tokens; underscores naturally separate tokens. Query tokens are deduplicated.

Each indexed passage is enriched with tokens from its parent directory (once) and its filename stem (ten times) to help match technical names and relevant modules.

Final BM25 configuration:

| Parameter | Value |
| --- | --- |
| Method | Lucene (BM25S default) |
| b | 0.5 |
| k1 | 1.5 (BM25S default) |
| Minimum token length | 3 |
| Markdown/text overlap | 65 words |
| Parent directory token weight | 1 |
| Filename stem token weight | 10 |

The same tokenization rules are used for indexing and queries. Retrieval returns the highest-ranked available BM25 results directly, without overlap filtering or reranking. No stemming or embedding model is used for retrieval.

## Answer generation

The original source spans are read from disk and combined with the question in a chat prompt. Qwen/Qwen3-0.6B runs on the CPU with reasoning mode disabled, greedy generation and a limit of 128 new tokens. The prompt instructs the model to answer from the supplied evidence and acknowledge insufficient information.

For batch answer generation, the model is loaded once and the retrieved sources and question IDs are preserved in the resulting JSON. The batch code checks the context length against the model's limit before generating an answer.

## Performance analysis

Recall@k measures the proportion of reference sources found among the first k retrieved passages. The official evaluator requires a matching file path and a character-span intersection-over-union (IoU) of at least 0.05.

The following results were measured with the official moulinette on the public datasets on December 11, 2026, using a maximum chunk size of 2,000 characters.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 60.0% | 84.0% | **89.0%** | 92.0% |
| Code | 99 | 50.5% | 74.7% | **83.8%** | 86.9% |

| Required metric | Target | Observed |
| --- | ---: | ---: |
| Documentation recall@5 | 80% | 89.0% |
| Code recall@5 | 50% | 83.8% |

The corpus contains 1,969 indexed files and produces 15,341 chunks. In the recorded campus run, chunking took approximately five seconds and tokenization approximately four seconds. The search loops processed roughly 2,100 questions per second. These are progress-bar measurements, not end-to-end timings; index loading, saving and other startup costs are not included. The subject's time limits are five minutes for indexing and 90 seconds for 200 retrieval queries.

These measurements concern the public datasets only and do not guarantee the same performance on unseen evaluation questions. Answer-generation quality and full end-to-end timings are not reported here.

## Design decisions and challenges

- Preserve source coordinates independently of the enriched index text so that the original evidence can be recovered accurately.
- Use AST structure and paragraph boundaries rather than relying solely on fixed-length character windows.
- Preserve technical identifiers and use filename weighting to improve retrieval of code and documentation.
- Keep a single persisted lexical index for both code and documentation.
- Experiments compared chunk sizes, overlap, BM25 settings, tokenization and source diversification. The 65-word overlap and a minimum token length of three were retained. Overlap-based diversification was removed: it improved public documentation recall@5 from 89% to 91% but did not improve code recall, so the simpler direct ranking was preferred.
- File sorting was removed after local experiments showed unchanged recall scores. Traversal order is not guaranteed, so tied scores may still be resolved differently on another filesystem.
- The corpus, datasets, model weights, generated indexes and outputs remain local and are excluded from Git.

## Resources

- [Assignment (English)](docs/subject_en.md) and [French translation](docs/subject_fr.md).
- [Python AST documentation](https://docs.python.org/3/library/ast.html)
- [Python regular expressions](https://docs.python.org/3/library/re.html)
- [BM25S](https://github.com/xhluca/bm25s)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python Fire](https://github.com/google/python-fire)
- [uv documentation](https://docs.astral.sh/uv/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [vLLM v0.10.1](https://github.com/vllm-project/vllm/tree/v0.10.1)

AI assistance was used to understand the subject, discuss the architecture and algorithms, suggest and review code changes, troubleshoot errors, design retrieval experiments, interpret moulinette results and prepare documentation. The reported recall measurements come from local runs of the official evaluator, not from AI estimates.

## License

Original project code is licensed under the [MIT License](LICENSE). The supplied assignment, corpus, datasets, dependencies and model weights retain their respective licenses.
