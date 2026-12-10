"""The console commands: each replaces this process with its native binary, arguments untouched."""
import os
import sys

from . import binary


def _run(name):
    path = binary(name)
    if not os.access(path, os.X_OK):
        sys.exit(f"localfold: {path} is missing or not executable - reinstall the localfold wheel")
    os.execv(path, [path, *sys.argv[1:]])


def af3():
    _run("af3")


def af2():
    _run("af2")


def ef2():
    _run("ef2")


def bioemu2():
    _run("bioemu2")


def fetch():
    _run("fetch")


def serve():
    from .serve import main
    main()


def fold():
    """Parse without importing optional dependencies, including for --help."""
    import argparse
    parser = argparse.ArgumentParser(prog="localfold fold", description="Fold a JSON or annotated CIF request using a resident native model")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--ccd", required=True)
    parser.add_argument("--bin-dir")
    parser.add_argument("--featurise-dir")
    parser.add_argument("--esmc-dir")
    parser.add_argument("--esm-dir")
    parser.add_argument("--seed", type=int, help="Override the request's seed")
    parser.add_argument("--num-recycles", type=int)
    parser.add_argument("--num-sampling-steps", type=int)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    from .annotated_cif import ModelRunner
    with ModelRunner(args.model, args.model_dir, ccd=args.ccd, bin_dir=args.bin_dir,
                     featurise_dir=args.featurise_dir, esmc_dir=args.esmc_dir, esm_dir=args.esm_dir,
                     num_recycles=args.num_recycles, num_sampling_steps=args.num_sampling_steps) as runner:
        runner.fold(args.input, args.output, seed=args.seed, save_full_outputs=not args.compact)


def main():
    """`localfold <command>`: serve, or one of the ports by name (af3, af2, ef2, bioemu2, fetch)."""
    commands = {"fold": fold, "af3": af3, "af2": af2, "ef2": ef2, "bioemu2": bioemu2, "fetch": fetch}
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit("usage: localfold serve [--port N] [--no-open]   the website on this machine, folding natively\n"
                 "       localfold af3|af2|ef2|bioemu2|fetch ...  a port's command (as cf-af3 ...)\n"
                 "       localfold fold --help                 native JSON and annotated CIF folding")
    name = sys.argv.pop(1)
    if name == "serve":
        from .serve import main as serve_main
        return serve_main()
    if name not in commands:
        sys.exit(f"localfold: no command {name!r} (serve, fold, af3, af2, ef2, bioemu2, fetch)")
    commands[name]()
