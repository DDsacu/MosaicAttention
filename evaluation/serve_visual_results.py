"""Serve a SparseVGGT visual-inference result for VSCode's integrated browser."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_RESULTS_ROOT = Path("evaluation/outputs/visual_inference")


def find_latest_result(root: Path) -> Path:
    candidates = [path for path in root.glob("*/index.html") if path.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No index.html found below {root.resolve()}")
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.parent.name)).parent


def resolve_result_dir(result_dir: Path | None, latest: bool, root: Path) -> Path:
    if result_dir is not None and latest:
        raise ValueError("Use either --result-dir or --latest, not both")
    selected = find_latest_result(root) if latest or result_dir is None else result_dir
    selected = selected.expanduser().resolve()
    if not (selected / "index.html").is_file():
        raise FileNotFoundError(f"Result directory has no index.html: {selected}")
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, help="Directory containing index.html")
    parser.add_argument("--latest", action="store_true", help="Serve the newest result directory")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result_dir = resolve_result_dir(args.result_dir, args.latest, args.results_root)
    handler = partial(SimpleHTTPRequestHandler, directory=str(result_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving SparseVGGT result: {result_dir}", flush=True)
    print(f"Preview URL: http://localhost:{args.port}/index.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
