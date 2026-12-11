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

The Makefile defaults to `K=5`; the examples above request ten sources for batch evaluation. Batch search results are saved in `data/output/search_results/UnansweredQuestions/` by default. The CLI also supports custom locations and index directories:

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
make answer QUERY="How is LoRA configured?" K=5
make answer_dataset
```

To generate answers for the code dataset using the Makefile output paths:

```sh
make answer_dataset STUDENT_SEARCH_RESULTS_PATH=data/output/search_results/UnansweredQuestions/dataset_code_public.json
```

Equivalent CLI examples using the custom locations from the previous section:

```sh
uv run python -m src answer "How is LoRA configured?" --k 5
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer
```

The Makefile saves answers under `data/output/search_results_and_answer/UnansweredQuestions/`. Batch generation writes the accumulated JSON after every completed answer. Interrupting generation with Ctrl+C preserves the last completed checkpoint. Automatic resume is not implemented; restarting the command generates answers from the beginning and replaces the previous output after the first completed answer.

### Evaluate retrieval and check code quality

The development `evaluate` command calculates mean recall@1, @3, @5 and @10 using the corresponding answered dataset as ground truth. It does not load the index or the language model.

```sh
make evaluate
make evaluate \
  STUDENT_SEARCH_RESULTS_PATH=data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  REFERENCE_DATASET=data/datasets/AnsweredQuestions/dataset_code_public.json
```

For the custom CLI output paths used above:

```sh
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/dataset_code_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

Run the supplied platform-specific moulinette externally for official evaluation. For example, with the Ubuntu executable placed in `moulinette/`:

```sh
./moulinette/moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000

./moulinette/moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 --max_context_length 2000

```

The application does not invoke or import the moulinette. The internal evaluator reproduced the official public-dataset recall scores at all four cutoffs in local testing.

```sh
make lint
make lint-strict
```

Other Makefile utilities are `make run ARGS='search "LoRA" --k 5'`, `make debug ARGS='search "LoRA" --k 5'` and `make clean` (removes Python and tooling caches).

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
Answer / JSON dataset (incremental checkpoints)

Saved retrieval results + answered dataset -> Evaluator -> Recall@k
```

| Component | Responsibility |
| --- | --- |
| `RagCli` | Python Fire commands, input validation, corpus traversal, batch processing and answer generation orchestration. |
| `Chunker` | Structural text and Python chunking with original character offsets. |
| `Tokenizer` | Lexical tokenization, identifier splitting and stop-word filtering. |
| `Retriever` | BM25 indexing, persistence, loading and ranked retrieval. |
| `Pipeline` | Load Qwen once per generation run, extract and validate source passages, build prompts and generate answers. |
| `Evaluator` | Match reference and retrieved sources by question ID and file path, compute span IoU and mean recall at four cutoffs. |
| `data_models.py` | Pydantic models for questions, source spans, search results and answers. |

The BM25 index is saved in `data/processed/bm25/`, alongside `sources.json`. The source list has the same order as the indexed chunks, allowing retrieved document IDs to map back to their file paths and character offsets. Batch search loads the index once for all questions.

## Chunking strategy

The maximum source span defaults to 2,000 characters and is configurable from 1 to 2,000.

- **Python:** use the abstract syntax tree (AST) to find top-level functions, asynchronous functions and classes, including decorators. Split oversized blocks at the last available newline, falling back to the character limit when necessary. Add the enclosing class name to indexed passages from classes.
- **Markdown and plain text:** prefer paragraph boundaries (double newlines), falling back to the character limit. Keep a 65-word overlap when the current passage contains more than 65 whitespace-delimited words. For Markdown, prepend the active heading hierarchy to the indexed passage.

Heading and class-name enrichment affects indexing only. Returned source coordinates always refer to the original text, with an exclusive end character index. Python offsets are calculated from newline positions in the decoded text rather than the AST's UTF-8 byte column offsets.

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

The original source spans are read from disk and combined with the question in a chat prompt. Each distinct source file is read once per question, and source boundaries are checked before slicing. Qwen/Qwen3-0.6B runs on the CPU with thinking mode disabled, greedy generation and a limit of 128 new tokens. The prompt asks for concise, precise answers grounded in the supplied evidence, preserving exact technical names, commands and identifiers. It also asks the model to acknowledge insufficient information and treat retrieved text as documents rather than instructions.

For batch answer generation, the model is loaded once and the retrieved sources and question IDs are preserved in the resulting JSON. All supplied retrieved sources are used; the number can be adjusted at the retrieval stage with `k`. The context length, including the 128-token generation allowance, is checked against the model's limit before inference. Empty source lists return an explanatory message.

After each answer, the accumulated results are written to a temporary file in the output directory, which replaces the final JSON only after writing succeeds. This protects the last completed checkpoint if generation is interrupted. Ctrl+C is handled centrally by the CLI with exit code 130. The command does not yet support automatic resume.

## Performance analysis

Recall@k measures the proportion of reference sources found among the first k retrieved passages, averaged over questions with reference sources. Each reference counts at most once, even if several retrieved spans match it. A match requires the same file path and a character-span intersection-over-union (IoU) of at least 0.05. IoU is the length of the intersection divided by the length of the union. Missing retrieval results count as zero recall for the corresponding question.

The following public-dataset scores were measured with the official moulinette and reproduced by the internal evaluator on December 11, 2026. Rebuilding the index with a maximum chunk size of 2,000 characters preserved all four scores on both datasets.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 60.0% | 84.0% | **89.0%** | 92.0% |
| Code | 99 | 50.5% | 74.7% | **83.8%** | 86.9% |

| Required metric | Target | Observed |
| --- | ---: | ---: |
| Documentation recall@5 | 80% | 89.0% |
| Code recall@5 | 50% | 83.8% |
| Whole-corpus indexing | <= 300 s | 12.747 s |
| Retrieval for 200 questions | <= 90 s | 8.344 s for 199 questions |

### End-to-end retrieval timings

The rebuilt index contains 15,341 chunks from 1,969 files. Wall-clock timings from `time` on the campus machine (Intel Core i5-10500, six physical cores, twelve hardware threads):

| Operation | Questions | Wall-clock time |
| --- | ---: | ---: |
| Index and persist the corpus | — | 12.747 s |
| Documentation retrieval (k=10) | 100 | 4.153 s |
| Code retrieval (k=10) | 99 | 4.191 s |
| Combined retrieval | 199 | 8.344 s |

These timings include command startup, index loading or saving as applicable, and JSON output. The combined retrieval time is the sum of two independent runs; the public datasets contain 199 questions, not exactly 200.

### Answer-generation benchmark

Three documentation questions were used to compare CPU generation times. All tests produced answers conveying the same technical information: the LoRA loading endpoint, an `lm_eval` command and the `embed` method.

| Configuration | Mean time per answer | Total command time |
| --- | ---: | ---: |
| 10 sources, original prompt | 92.02 s | 4 min 55.12 s |
| 5 sources, original prompt | 46.15 s | 2 min 23.79 s |
| 5 sources, current concise prompt | 46.68 s | 2 min 25.30 s |

Using five instead of ten sources nearly halved the average generation time on this small sample. The revised prompt did not improve speed. CPU inference remains the main bottleneck, so the number of sources should be chosen according to the required recall and available generation time.

### Validation and limitations

- The internal evaluator matched the official recall results on both public datasets.
- `make lint` passed on all nine source files during local testing.
- Fourteen invalid-input command tests covered missing paths, empty queries, invalid chunk sizes and nonpositive k values; no Python traceback or unnecessary model loading was observed.
- A three-question batch completed successfully with both five and ten sources. Full-dataset answer generation and systematic answer-quality evaluation have not been performed.
- Interrupting a three-question generation after the first answer preserved a valid JSON file containing that answer. Interruption during the temporary-file write itself was not tested.
- Results are specific to the public datasets and test machine; they do not guarantee identical performance on unseen questions or different hardware.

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

AI assistance was used to understand the subject, discuss the architecture and algorithms, suggest and review code changes, troubleshoot errors, design retrieval experiments, interpret moulinette results and prepare documentation. The reported recall measurements and timings come from local command runs, not from AI estimates.

## License

Original project code is licensed under the [MIT License](LICENSE). The supplied assignment, corpus, datasets, dependencies and model weights retain their respective licenses.
