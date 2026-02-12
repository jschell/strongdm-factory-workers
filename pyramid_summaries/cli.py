import argparse
import json
import sys

from pyramid_summaries import PyramidGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pyramid summaries of code")
    parser.add_argument("file", help="Path to code file to summarize")
    parser.add_argument(
        "--model",
        "-m",
        default="claude-3-5-sonnet-20250929",
        help="LLM model to use (default: claude-3-5-sonnet-20250929)",
    )
    parser.add_argument(
        "--words",
        "-w",
        nargs="+",
        type=int,
        help="Word counts for pyramid levels (default: 4 8 16 32 64)",
    )
    parser.add_argument("--output", "-o", help="Output JSON file path")
    parser.add_argument(
        "--stream",
        "-s",
        action="store_true",
        help="Stream output as it's generated",
    )

    args = parser.parse_args()

    try:
        with open(args.file, "r") as f:
            code = f.read()
    except (OSError, FileNotFoundError, PermissionError) as e:
        print(f"Error reading file '{args.file}': {e}", file=sys.stderr)
        sys.exit(1)

    try:
        generator = PyramidGenerator(model=args.model)

        if args.stream:
            current_word_count: int | None = None
            for word_count, chunk in generator.generate_pyramid_streaming(code, args.words):
                if word_count != current_word_count:
                    if current_word_count is not None:
                        print()
                    print(f"\n{word_count} words: ", end="", flush=True)
                    current_word_count = word_count
                print(chunk, end="", flush=True)
            if current_word_count is not None:
                print()
        else:
            pyramid = generator.generate_pyramid(code, args.words)

            if args.output:
                try:
                    with open(args.output, "w") as f:
                        json.dump(pyramid, f, indent=2)
                    print(f"Pyramid saved to {args.output}")
                except (OSError, PermissionError) as e:
                    print(
                        f"Error writing output file '{args.output}': {e}",
                        file=sys.stderr,
                    )
                    sys.exit(1)
            else:
                for word_count, summary in pyramid.items():
                    print(f"\n{word_count} words:")
                    print(summary)
    except RuntimeError as e:
        print(f"Error generating summaries: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
