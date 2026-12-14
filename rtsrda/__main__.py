"""Release, replay, or construct a local input bundle. See docs/RTSRDA.md."""

import argparse
import json
from pathlib import Path

from .demo import sample
from .pipeline import backtest, release


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def write(path, data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="local fictional end-to-end run")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    adapt = commands.add_parser("beijing", help="convert the existing Beijing workbook")
    adapt.add_argument("--data", type=Path, required=True)
    adapt.add_argument("--edges", type=Path, required=True)
    adapt.add_argument("--origin", type=int, required=True, help="last fully observed week")
    adapt.add_argument("--k", type=int)
    adapt.add_argument("--forecasts", type=Path, help="dated weather forecast vintages (optional)")
    adapt.add_argument("--out", type=Path, required=True, help="destination bundle file")
    run = commands.add_parser("run", help="issue a forecast and diagnosis")
    run.add_argument("bundle", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--llm",
        action="store_true",
        help="send de-identified evidence, including narratives, to configured endpoint",
    )
    run.add_argument("--events", type=Path, help="append event-level JSON records")
    run.add_argument("--sites", type=Path, help="append point-specific engineering facts (JSON)")
    run.add_argument(
        "--geojson", type=Path, help="boundary FeatureCollection with area_id properties"
    )
    run.add_argument(
        "--feedback", type=Path, help="reviewed site facts, effective from available_at"
    )
    run.add_argument("--library", type=Path, help="local audited JSONL library")
    run.add_argument("--mappings", type=Path, help="reviewed knowledge mappings")
    evaluate = commands.add_parser(
        "backtest", help="separate rolling evaluation, never used as input"
    )
    evaluate.add_argument("bundle", type=Path)
    evaluate.add_argument("--first-target", type=int, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    for action in (run, evaluate):
        action.add_argument(
            "--tuning-dir",
            type=Path,
            help="month-end selected tree and state grid (recalibrate every origin)",
        )
    evaluate.add_argument(
        "--assume-workbook-forecasts",
        type=Path,
        help="historical sensitivity only: assume workbook weather was forecast at issue",
    )
    args = parser.parse_args()
    if args.command == "beijing":
        from .research import beijing

        data = beijing(
            args.data,
            args.edges,
            args.origin,
            args.k,
            json.loads(read(args.forecasts)) if args.forecasts else None,
        )
        write(args.out, data)
        print(f"Saved {len(data['areas'])} areas, through {args.origin}: {args.out}")
        return
    data = sample() if args.command == "demo" else json.loads(read(args.bundle))
    if args.command in ("backtest", "run") and args.tuning_dir:
        from .research import load_tuning

        data["settings"].update(load_tuning(args.tuning_dir))
    if args.command == "backtest":
        scores = backtest(data, args.first_target, workbook_weather=args.assume_workbook_forecasts)
        if scores["overlaps_development"]:
            print("Development replay: evaluated periods overlap hyperparameter selection.")
        if args.assume_workbook_forecasts:
            print("Sensitivity only: workbook forecast vintages are not independently verified.")
        write(args.out / "evaluation.json", scores)
        print(f"Scored {len(scores['periods'])} origins: {args.out}")
        return
    client = None
    if args.command == "demo":
        write(args.out / "bundle.json", data)
    else:
        for key in ("events", "sites"):
            file = getattr(args, key)
            if file:
                records = json.loads(read(file))
                if not isinstance(records, list):
                    parser.error(f"--{key} expects a JSON array")
                data.setdefault(key, []).extend(records)
        if args.geojson:
            data["geojson"] = json.loads(read(args.geojson))
        if bool(args.library) != bool(args.mappings):
            parser.error("--library requires --mappings and vice versa")
        if args.library:
            from .library import load_library

            data.setdefault("knowledge", []).extend(
                load_library(args.library, json.loads(read(args.mappings)))
            )
        if args.feedback:
            reviews = json.loads(read(args.feedback))
            if not isinstance(reviews, list):
                parser.error("--feedback expects a JSON array")
            for review in reviews:
                if (
                    not isinstance(review, dict)
                    or not isinstance(review.get("facts"), dict)
                    or not all(
                        review.get(k)
                        for k in (
                            "area_id",
                            "site_id",
                            "reviewer",
                            "reason",
                            "available_at",
                            "run_id",
                        )
                    )
                ):
                    parser.error("Incomplete site review")
            data.setdefault("sites", []).extend(reviews)
        if args.llm:
            from agent.src.llm_client import LLMClient

            client = LLMClient()
            if not client.available:
                parser.error("LLM not configured. Check agent/.env or remove --llm")
    report = release(data, client)
    write(args.out / "report.json", report)
    print(f"{report['run_id']}  t={report['origin']}  K={report['k']}  {args.out/'report.json'}")


if __name__ == "__main__":
    main()
