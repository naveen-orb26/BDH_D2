"""LogPulse command line.

    python -m logpulse.cli download --dataset all
    python -m logpulse.cli parse    --dataset proxifier [--sample]
    python -m logpulse.cli profile  --dataset proxifier
    python -m logpulse.cli chunk    --dataset proxifier
    python -m logpulse.cli parser-accuracy --dataset all
    python -m logpulse.cli detect   --dataset proxifier
    python -m logpulse.cli evaluate --dataset proxifier
    python -m logpulse.cli analyse  --dataset proxifier
    python -m logpulse.cli all      --dataset proxifier      (parse -> profile -> chunk -> detect -> evaluate -> analyse)
"""
import argparse
import sys

from logpulse.common.config import DATASETS, check_dataset


def cmd_download(ds, a):
    from logpulse.ingest import download
    download.prepare_sample(ds)
    download.prepare_raw(ds)
    download.prepare_index(ds)


def cmd_parse(ds, a):
    from logpulse.ingest.parser import parse_dataset
    from logpulse.ingest.store import read_table
    parse_dataset(ds, sample=a.sample, max_lines=a.max_lines)
    tpl = read_table(ds, "templates", sample=a.sample)
    print(f"[{ds}] {'sample ' if a.sample else ''}template count: {len(tpl)}")


def cmd_profile(ds, a):
    from logpulse.ingest.profile import build_profile
    build_profile(ds)


def cmd_chunk(ds, a):
    from logpulse.detect.features import build_units
    build_units(ds)


def cmd_parser_accuracy(ds, a):
    from logpulse.eval.parser_accuracy import evaluate_parser
    evaluate_parser(ds)


def cmd_detect(ds, a):
    from logpulse.detect.run import run_detection
    run_detection(ds)


def cmd_evaluate(ds, a):
    from logpulse.eval.evaluator import evaluate
    evaluate(ds)


def cmd_analyse(ds, a):
    from logpulse.agents.graph import run_agents
    run_agents(ds, no_llm=a.no_llm)


def cmd_all(ds, a):
    for step in [cmd_parse, cmd_profile, cmd_chunk, cmd_detect, cmd_evaluate, cmd_analyse]:
        step(ds, a)


COMMANDS = {"download": cmd_download, "parse": cmd_parse, "profile": cmd_profile, "chunk": cmd_chunk,
            "parser-accuracy": cmd_parser_accuracy, "detect": cmd_detect, "evaluate": cmd_evaluate,
            "analyse": cmd_analyse, "all": cmd_all}


def main(argv=None):
    p = argparse.ArgumentParser(prog="logpulse")
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("--dataset", required=True, help=f"one of {DATASETS} or 'all'")
    p.add_argument("--sample", action="store_true", help="use the LogHub 2k sample (parse only)")
    p.add_argument("--max-lines", type=int, default=None)
    p.add_argument("--no-llm", action="store_true", help="force the rules path in the agents")
    a = p.parse_args(argv)
    datasets = DATASETS if a.dataset == "all" else [check_dataset(a.dataset)]
    for ds in datasets:
        COMMANDS[a.command](ds, a)


if __name__ == "__main__":
    sys.exit(main())
