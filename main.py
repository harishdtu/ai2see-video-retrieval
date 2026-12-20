import argparse
import json
from pathlib import Path

from src.retrieval import build, load, rank, read_queries


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--videos", type=Path, required=True)
    index.add_argument("--fps", type=float, default=2)
    index.add_argument("--batch", type=int, default=4)
    search = commands.add_parser("search")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--queries", type=Path, required=True)
    for command in (index, search):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "search":
            queries = read_queries(args.queries)
        from src.model import Encoder

        encoder = Encoder()
        if args.command == "index":
            print(build(args.videos, args.out, encoder, args.fps, args.batch))
        else:
            db = load(args.index, encoder.weights)
            answers = []
            for i in range(0, len(queries), 16):
                group = queries[i : i + 16]
                answers.extend(rank(db, group, encoder.text(group)))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(answers, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
