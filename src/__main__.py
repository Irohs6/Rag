"""Expose the RAG command-line interface and report errors."""

import sys
import fire
from .rag_cli import RagCli


if __name__ == "__main__":
    try:
        fire.Fire(RagCli())
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.", file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, SyntaxError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
