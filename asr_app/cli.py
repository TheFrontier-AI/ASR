# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""Command line.

  asr serve                       web UI + API
  asr transcribe FILE...          one-off transcription
  asr batch INPUT... -o OUT       work through a whole set (folders, files, .zip) until every file is
                                  done; resumable, retries transient errors, writes OUT/_batch.json
  asr bench --url URL --file F    load test an OpenAI-compatible server at several concurrency levels
"""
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


def _collect_inputs(inputs: list[str], tmp: Path) -> list[tuple[str, Path]]:
    """(relative output name, media path) for files, folders (recursive) and zips."""
    from .archive import ArchiveError, extract_media, is_media
    out: list[tuple[str, Path]] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and is_media(f.name) and not any(x.startswith(".") for x in f.relative_to(p).parts):
                    out.append((str(f.relative_to(p)), f))
        elif p.is_file() and p.suffix.lower() == ".zip":
            try:
                members = extract_media(p, tmp / p.stem, max_files=10**6, max_total_bytes=1 << 42)
            except ArchiveError as e:
                print(f"skip {p}: {e}", file=sys.stderr)
                continue
            out += [(d if d.startswith(p.stem + "/") else f"{p.stem}/{d}", path) for d, path, _ in members]
        elif p.is_file():
            out.append((p.name, p))
        else:
            print(f"skip {raw}: not found", file=sys.stderr)
    return out


def cmd_batch(args: argparse.Namespace) -> int:
    import json
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .backends import make_backend
    from .formats import render
    from .transcribe import transcribe_file

    s = Settings.from_env()
    if args.backend:
        s.backend = args.backend
    if args.url:
        s.vllm_base_url = args.url.rstrip("/")
    if args.key:
        s.vllm_api_key = args.key
    if args.concurrency:
        s.concurrency = args.concurrency
    if args.retries is not None:
        s.retries = args.retries
    chunk_s = s.chunk_s if args.chunk is None else args.chunk
    lang = None if args.language == "auto" else args.language
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "_batch.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"files": {}}
    files = manifest["files"]
    tmp = out / ".asr_extract"
    items = _collect_inputs(args.inputs, tmp)
    if not items:
        print("nothing to do: no audio/video files found", file=sys.stderr)
        return 1

    def outputs(rel: str) -> list[Path]:
        stem = Path(rel).with_suffix("")
        return [out / f"{stem}.{fmt}" for fmt in args.formats]

    todo = [(rel, p) for rel, p in items
            if args.force or not (files.get(rel, {}).get("status") == "done" and all(o.is_file() for o in outputs(rel)))]
    skipped = len(items) - len(todo)
    backend = make_backend(s)
    print(f"{len(items)} files · {skipped} already done · {len(todo)} to do · backend={s.backend} "
          f"model={backend.model} · {args.workers} files at once · concurrency {getattr(backend, 'concurrency', 1)}",
          file=sys.stderr)
    lock = threading.Lock()
    t0 = time.time()
    counters = {"ok": 0, "fail": 0, "audio": 0.0}

    def save_manifest() -> None:
        manifest["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmpf = manifest_path.with_suffix(".tmp")
        tmpf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        tmpf.replace(manifest_path)

    def run(rel: str, src: Path) -> tuple[str, dict]:
        t1 = time.time()
        try:
            t = transcribe_file(src, backend, lang, chunk_s, None, parallel=s.concurrency)
            for o, fmt in zip(outputs(rel), args.formats):
                o.parent.mkdir(parents=True, exist_ok=True)
                o.write_text(render(t, fmt)[0], encoding="utf-8")
            return rel, {"status": "done", "language": t.language, "duration": round(t.duration, 2),
                         "seconds": round(time.time() - t1, 2), "outputs": [str(o.relative_to(out)) for o in outputs(rel)]}
        except Exception as e:  # noqa: BLE001
            return rel, {"status": "error", "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t1, 2)}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(run, rel, p) for rel, p in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            rel, rec = fut.result()
            with lock:
                files[rel] = rec
                ok = rec["status"] == "done"
                counters["ok" if ok else "fail"] += 1
                counters["audio"] += rec.get("duration", 0.0)
                save_manifest()
                el = time.time() - t0
                eta = el / n * (len(todo) - n)
                info = f"{rec['duration']:.0f}s audio in {rec['seconds']:.1f}s" if ok else rec["error"][:120]
                print(f"[{n:>{len(str(len(todo)))}}/{len(todo)}] {'ok  ' if ok else 'FAIL'} {rel}  {info}  "
                      f"(ok {counters['ok']}, failed {counters['fail']}, ETA {eta/60:.1f} min)", file=sys.stderr)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    el = time.time() - t0
    failed = [k for k, v in files.items() if v.get("status") != "done"]
    print(f"finished in {el/60:.1f} min · {counters['ok']} ok · {counters['fail']} failed · "
          f"{counters['audio']/60:.1f} min of audio ({counters['audio']/max(el, 1e-9):.1f}x real time) · "
          f"manifest {manifest_path}", file=sys.stderr)
    if failed:
        print("failed (run the same command again to retry them):\n  " + "\n  ".join(failed), file=sys.stderr)
    return 1 if failed else 0


def cmd_bench(args: argparse.Namespace) -> int:
    import statistics
    import tempfile
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    import numpy as np

    from .audio import SR, read_wav, to_wav16k, write_wav

    base = args.url.rstrip("/")
    metrics_url = args.metrics or (base[:-3] + "/metrics" if base.endswith("/v1") else "")
    headers = {"Authorization": f"Bearer {args.key}"} if args.key else {}
    with tempfile.TemporaryDirectory() as td:
        wav = to_wav16k(Path(args.file), Path(td) / "in.wav")
        y = read_wav(wav)
        n = int(args.seconds * SR)
        if len(y) < n:
            y = np.tile(y, n // max(1, len(y)) + 1)
        clip = write_wav(y[:n], Path(td) / "clip.wav")
        data = clip.read_bytes()
        model = args.model
        if not model:
            try:
                model = httpx.get(f"{base}/models", headers=headers, timeout=10).json()["data"][0]["id"]
            except Exception:  # noqa: BLE001
                model = "openai/whisper-large-v3-turbo"
        print(f"server {base} · model {model} · clip {args.seconds:.0f}s audio · "
              f"metrics {metrics_url or 'off'}", file=sys.stderr)
        client = httpx.Client(timeout=600, limits=httpx.Limits(max_connections=max(args.concurrency) + 8))

        def one() -> tuple[bool, float, str]:
            t = time.time()
            try:
                r = client.post(f"{base}/audio/transcriptions", headers=headers,
                                data={"model": model, "language": args.language, "response_format": "json"},
                                files={"file": ("clip.wav", data, "audio/wav")})
                return r.status_code == 200, time.time() - t, "" if r.status_code == 200 else f"{r.status_code} {r.text[:80]}"
            except Exception as e:  # noqa: BLE001
                return False, time.time() - t, str(e)[:80]

        def scrape(stop: threading.Event, peak: dict) -> None:
            while not stop.is_set():
                try:
                    for line in httpx.get(metrics_url, timeout=2).text.splitlines():
                        if line.startswith("#"):
                            continue
                        name, _, val = line.rpartition(" ")
                        key = name.split("{")[0]
                        if key in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "vllm:num_requests_running",
                                   "vllm:num_requests_waiting"):
                            peak[key] = max(peak.get(key, 0.0), float(val))
                except Exception:  # noqa: BLE001
                    pass
                stop.wait(0.25)

        one()  # warm-up
        print(f"{'conc':>5} {'reqs':>5} {'ok':>4} {'wall s':>7} {'req/s':>6} {'audio s/s':>9} "
              f"{'p50 s':>6} {'p95 s':>6} {'running':>7} {'waiting':>7} {'KV peak':>7}")
        for c in args.concurrency:
            total = max(args.requests, 2 * c)
            peak: dict = {}
            stop = threading.Event()
            th = threading.Thread(target=scrape, args=(stop, peak), daemon=True)
            if metrics_url:
                th.start()
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=c) as ex:
                res = list(ex.map(lambda _: one(), range(total)))
            wall = time.time() - t0
            stop.set()
            lat = sorted(r[1] for r in res if r[0])
            ok = len(lat)
            p50 = statistics.median(lat) if lat else float("nan")
            p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else float("nan")
            kv = peak.get("vllm:kv_cache_usage_perc", peak.get("vllm:gpu_cache_usage_perc"))
            print(f"{c:>5} {total:>5} {ok:>4} {wall:>7.1f} {ok/wall:>6.2f} {ok*args.seconds/wall:>9.1f} "
                  f"{p50:>6.2f} {p95:>6.2f} {peak.get('vllm:num_requests_running', float('nan')):>7.0f} "
                  f"{peak.get('vllm:num_requests_waiting', float('nan')):>7.0f} "
                  f"{(kv*100 if kv is not None else float('nan')):>6.1f}%", flush=True)
            errs = [r[2] for r in res if not r[0]]
            if errs:
                print(f"      {len(errs)} failed, e.g. {errs[0]}", file=sys.stderr)
    return 0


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
    bt = sub.add_parser("batch", help="transcribe a whole set of files/folders/zips until all are done (resumable)")
    bt.add_argument("inputs", nargs="+", help="audio/video files, folders (searched recursively) or .zip files")
    bt.add_argument("-o", "--out", required=True, help="output folder (transcripts + _batch.json)")
    bt.add_argument("-l", "--language", default="auto")
    bt.add_argument("-f", "--formats", nargs="+", default=["txt", "srt"], choices=["txt", "srt", "vtt", "json"])
    bt.add_argument("-c", "--concurrency", type=int, help="max requests in flight to the server (default ASR_CONCURRENCY)")
    bt.add_argument("-w", "--workers", type=int, default=4, help="files processed at the same time (default 4)")
    bt.add_argument("--retries", type=int, help="retries per chunk on connection errors / 429 / 5xx (default 3)")
    bt.add_argument("--url", help="OpenAI-compatible base URL (default VLLM_BASE_URL)")
    bt.add_argument("--key", help="API key for --url")
    bt.add_argument("--backend", choices=["vllm", "mlx", "whisper", "fake"])
    bt.add_argument("--chunk", type=float, help="chunk seconds (0 = send whole files, e.g. to an ASR server's /v1)")
    bt.add_argument("--force", action="store_true", help="redo files that are already done")
    bt.set_defaults(fn=cmd_batch)
    bn = sub.add_parser("bench", help="load test an OpenAI-compatible transcription server")
    bn.add_argument("--url", default="http://127.0.0.1:8100/v1", help="base URL ending in /v1 (vLLM or this server)")
    bn.add_argument("--file", required=True, help="audio file to send (cut/looped to --seconds)")
    bn.add_argument("--seconds", type=float, default=20.0, help="clip length per request (default 20 = one chunk)")
    bn.add_argument("-c", "--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    bn.add_argument("-n", "--requests", type=int, default=64, help="requests per level (at least 2x concurrency)")
    bn.add_argument("-l", "--language", default="th")
    bn.add_argument("--model", default="")
    bn.add_argument("--key", default="")
    bn.add_argument("--metrics", default="", help="vLLM /metrics URL (default: derived from --url)")
    bn.set_defaults(fn=cmd_bench)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
