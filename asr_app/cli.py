"""Command line: `asr serve` (web UI) and `asr transcribe FILE...`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    s = Settings.from_env()
    host = args.host or s.host
    port = args.port or s.port
    ssl = {}
    if s.ssl_cert and s.ssl_key:
        ssl = {"ssl_certfile": s.ssl_cert, "ssl_keyfile": s.ssl_key}
    print(f"ASR web UI  {'https' if ssl else 'http'}://{host}:{port}   backend={s.backend} model={s.model_name()}")
    uvicorn.run("asr_app.server:factory", factory=True, host=host, port=port, reload=args.reload, **ssl)
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    from .backends import make_backend
    from .formats import render
    from .transcribe import transcribe_file
    s = Settings.from_env()
    if args.backend:
        s.backend = args.backend
    backend = make_backend(s)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for f in args.files:
        src = Path(f)
        if not src.is_file():
            print(f"skip {f}: not a file", file=sys.stderr); rc = 1; continue
        print(f"== {src.name}", file=sys.stderr)
        t = transcribe_file(src, backend, None if args.language == "auto" else args.language,
                            s.chunk_s if args.chunk is None else args.chunk,
                            progress=lambda p, m: print(f"   {p*100:5.1f}%  {m}", file=sys.stderr))
        for fmt in args.formats:
            body, _ = render(t, fmt)
            if out_dir:
                (out_dir / f"{src.stem}.{fmt}").write_text(body, encoding="utf-8")
            elif len(args.formats) == 1:
                sys.stdout.write(body)
            else:
                print(f"--- {fmt}\n{body}")
        if out_dir:
            print(f"   wrote {', '.join(f'{src.stem}.{x}' for x in args.formats)} to {out_dir}", file=sys.stderr)
    return rc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="asr", description="Whisper speech-to-text (vLLM / MLX / local)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve", help="run the web UI + API")
    sv.add_argument("--host"); sv.add_argument("--port", type=int); sv.add_argument("--reload", action="store_true")
    sv.set_defaults(fn=cmd_serve)
    tr = sub.add_parser("transcribe", help="transcribe files from the command line")
    tr.add_argument("files", nargs="+")
    tr.add_argument("-l", "--language", default="auto")
    tr.add_argument("-f", "--formats", nargs="+", default=["txt"], choices=["txt", "srt", "vtt", "json"])
    tr.add_argument("-o", "--out", help="output directory (default: print to stdout)")
    tr.add_argument("--backend", choices=["vllm", "mlx", "whisper", "fake"])
    tr.add_argument("--chunk", type=float, help="chunk seconds (0 = whole file)")
    tr.set_defaults(fn=cmd_transcribe)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
