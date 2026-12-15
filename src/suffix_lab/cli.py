import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from .assets import ROOT


def configuration(args):
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.smoke:
        config.update(prompts_per_dataset=5, prefixes_per_prompt=3, reference_tokens=256,
                      test2_events=24, oracle_subset_limit=4, bootstrap_samples=200)
    if not 0 < config["prefixes_per_prompt"] <= 5 or config["proposal_length"] != 32:
        raise ValueError("This protocol requires proposal32 and 1–5 prefixes")
    if (config["physical_block_size"], config["subblock_size"]) != (32, 8):
        raise ValueError("This protocol requires physical32 / active8")
    if set(config["redrafters"]) != {"dllm_top1", "ar_greedy"} or len(config["redrafters"]) != 2:
        raise ValueError("Both redrafters must run exactly once")
    if config["conditioning_anchor_count"] < 1 or config["conditioning_probe_tokens"] < 1:
        raise ValueError("Conditioning needs positive anchor count and probe horizon")
    if config["test2_events"] < 2:
        raise ValueError("Test2 needs a budget for both cohorts")
    if not config["conditioning_seeds"] or len(set(config["conditioning_seeds"])) != len(config["conditioning_seeds"]):
        raise ValueError("Conditioning seeds must be nonempty and unique")
    return config


def legacy_main(argv):
    parser = argparse.ArgumentParser(description="Offline suffix diagnostics; no online speedup claims")
    parser.add_argument("command", choices=["prepare", "preflight", "run", "analyze", "pack", "restore", "import-checkpoint"])
    parser.add_argument("--config", default=str(ROOT / "configs/math_gsm8k.json"))
    parser.add_argument("--assets", default="assets/pilot")
    parser.add_argument("--output", default="outputs/pilot")
    parser.add_argument("--smoke", action="store_true", help="Separate 5+5 smoke identity; use separate output/assets")
    parser.add_argument("--stage", choices=["all", "references", "test1", "test2"], default="all")
    parser.add_argument("--archive")
    parser.add_argument("--checkpoint-root")
    parser.add_argument("--revision")
    args = parser.parse_args(argv)
    config = configuration(args)
    if args.command == "import-checkpoint":
        from .migration import import_checkpoint
        if not args.checkpoint_root or not args.revision:
            parser.error("import-checkpoint requires --checkpoint-root and --revision")
        import_checkpoint(args.checkpoint_root, args.output, config, args.revision)
    elif args.command == "prepare":
        from .assets import prepare
        prepare(config, args.assets)
    elif args.command == "restore":
        from .experiment import restore
        if not args.archive:
            parser.error("restore requires --archive")
        restore(args.archive, args.output)
    elif args.command == "pack":
        from .experiment import pack
        print(pack(args.output))
    elif args.command == "analyze":
        from .analysis import analyze
        print(json.dumps(analyze(args.output, config["bootstrap_samples"]), indent=2))
    else:
        from .assets import read_assets
        from .runtime import preflight
        manifest = read_assets(args.assets, config)
        if args.command == "preflight":
            print(json.dumps(preflight(manifest, config, args.output), indent=2))
        else:
            from .experiment import Runner
            result = Runner(config, manifest, args.output, args.stage).run()
            print("Run status:", result)
            if result != "complete":
                raise SystemExit(75)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    legacy_commands = {"prepare", "preflight", "analyze", "pack", "restore", "import-checkpoint"}
    if args and (args[0] in legacy_commands or (args[0] == "run" and "--suite" not in args
                                                and not any(arg.startswith("--suite=") for arg in args))):
        return legacy_main(args)
    parser = argparse.ArgumentParser(description="Run, replay and report paper suites")
    parser.add_argument("command", choices=["run", "replay", "report", "kaggle"])
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return
    command = parser.parse_args(args[:1]).command
    commands = {
        "run": "benchmark_full_eval.py",
        "replay": "memory_scaling_analysis.py",
    }
    if command in commands:
        return run_script(commands[command], args[1:])
    if command == "report":
        from zipfile import ZipFile

        from .evaluation.suites import load_suites

        report = argparse.ArgumentParser(prog="suffix-lab report")
        report.add_argument("results", type=Path)
        report.add_argument("--output", type=Path, required=True)
        options = report.parse_args(args[1:])
        if options.results.is_dir():
            metadata = json.loads((options.results / "manifest.json").read_text(encoding="utf-8"))
        else:
            with ZipFile(options.results) as archive:
                metadata = json.loads(archive.read("manifest.json"))
        spec = load_suites(ROOT / "configs/suites").get(metadata.get("suite"))
        script = "memory_e2e_report.py" if spec and spec.memory else "full_eval_report.py"
        return run_script(script, [str(options.results), "--output", str(options.output)])
    return write_kaggle_cell(args[1:])


def run_script(script, args):
    return subprocess.call([sys.executable, str(ROOT / "scripts" / script), *args])


def write_kaggle_cell(argv):
    from .evaluation.suites import load_suites

    suites = load_suites(ROOT / "configs/suites")
    cli = argparse.ArgumentParser(prog="suffix-lab kaggle")
    cli.add_argument("--revision", required=True)
    cli.add_argument("--suite", default="main", choices=tuple(suites))
    cli.add_argument("--input", default="/kaggle/input/datasets/ainzkhail/e2e-final")
    cli.add_argument("--bundle")
    cli.add_argument("--resume")
    cli.add_argument("--hours", type=float, default=11.0)
    cli.add_argument("--max-new", type=int, default=256)
    cli.add_argument("--smoke-per-domain", type=int, choices=range(1, 6))
    cli.add_argument("--output", type=Path)
    args = cli.parse_args(argv)
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        cli.error("Use a complete commit SHA reachable on GitHub")
    if suites[args.suite].requires_bundle != bool(args.bundle):
        cli.error("Supply --bundle only for a suite configured to use one")
    if not 0 < args.hours < float("inf") or not 1 <= args.max_new <= 256:
        cli.error("Use finite positive hours and max-new in 1..256")
    payload = ["--suite", args.suite, "--input", args.input,
               "--hours", str(args.hours), "--max-new", str(args.max_new)]
    if args.bundle:
        payload.extend(["--bundle", args.bundle])
    if args.resume:
        payload.extend(["--resume", args.resume])
    if args.smoke_per_domain:
        payload.extend(["--smoke-per-domain", str(args.smoke_per_domain)])
    template = (ROOT / "kaggle/full_eval_cell.py.in").read_text(encoding="utf-8")
    cell = template.replace("__REVISION__", repr(args.revision)).replace("__OPTIONS__", repr(payload))
    if args.output:
        args.output.write_text(cell, encoding="utf-8")
    else:
        print(cell, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
