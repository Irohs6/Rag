import fire
from .rag_cli import RagCli
import sys


if __name__ == "__main__":
    try:
        fire.Fire(RagCli())
    except KeyboardInterrupt:
        print("Operation cancelled by user.")
        sys.exit(130)
    except (ValueError,
            OSError,
            SyntaxError,
            TypeError,
            AttributeError,
            RuntimeError,
            MemoryError,
            ) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
