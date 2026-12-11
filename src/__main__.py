import sys
import fire
from .rag_cli import RagCli


if __name__ == "__main__":
    try:
        fire.Fire(RagCli())
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
