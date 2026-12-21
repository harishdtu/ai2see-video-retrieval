import argparse
import json
from pathlib import Path

from src.retrieval import build, load, read_queries
from src.search import Search
from src.spatial import extend, regions
from src.rejection import CONFIG


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--videos", type=Path, required=True)
    index.add_argument("--fps", type=float, default=2)
    index.add_argument("--batch", type=int, default=4)
    index.add_argument("--views", choices=("global", "spatial"), default="spatial")
    search = commands.add_parser("search")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--queries", type=Path, required=True)
    search.add_argument("--mode", choices=("global", "local", "fusion"))
    search.add_argument("--rejection", choices=("off", "absolute", "agreement"))
    search.add_argument(
        "--temporal", choices=("off", "target", "ordered"), default="ordered"
    )
    search.add_argument("--no-cache", action="store_true")
    search.add_argument("--diagnostics", type=Path)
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
            if args.views == "spatial":
                print(
                    extend(
                        args.videos, args.out, args.out, encoder, args.fps, args.batch
                    )
                )
        else:
            db = load(args.index, encoder.weights)
            local = (
                None
                if args.mode == "global"
                else regions(args.index, db[0], allow_legacy=args.mode is None)
            )
            fused = local is not None and args.mode != "local"
            if not fused and args.rejection not in (None, "off"):
                parser.error("Rejection requires fused spatial scores")
            policy = args.rejection or (CONFIG["default"] if fused else "off")
            engine = Search(
                encoder,
                db,
                local,
                policy,
                args.temporal,
                0 if args.no_cache else 128,
                0 if args.mode == "local" else 0.5,
            )
            answers, details = engine.search(queries)
            if args.diagnostics:
                args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
                args.diagnostics.write_text(
                    json.dumps(details, indent=2) + "\n", encoding="utf-8"
                )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(answers, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
