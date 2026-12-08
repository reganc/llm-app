#!/usr/bin/env python3
"""Measure Ollama's speed on this GPU, optionally at several power limits.

Run it on the machine with the GPU, with the stack up (Ollama on :11434).

    python3 scripts/gpu_bench.py                          # at the current power limit
    sudo python3 scripts/gpu_bench.py --limits 170,150,130,110
    python3 scripts/gpu_bench.py --label mem+500 --json bench-mem500.json

Two workloads, each sent straight to Ollama (no gateway, no search, no memory):

  generation  a short question and up to --tokens tokens of answer. Its speed
              (tokens/s) is what you feel in chat.
  prompt      a ~4,000-token document and a short answer. Its speed is how fast
              a long upload or a page of search results is read in.

While each request runs, `nvidia-smi` samples power, clocks and temperature every
200 ms, so each result also shows the watts it took and the energy per token.

Fair comparisons:
  * Every request starts with a different first word, so Ollama's prompt cache
    never lets a later run skip work an earlier one did.
  * Temperature 0 and a fixed seed; thinking off (the default model is a
    thinking model, and its reasoning would vary the length).
  * num_ctx is left to the server (OLLAMA_CONTEXT_LENGTH), so the benchmark uses
    the same loaded model as the stack instead of forcing a reload.
  * The stack keeps running. A routine, Telegram question or the overnight
    refine/distill window (23:00-06:00) can share the GPU and skew a run; the
    script checks the GPU is idle before it starts and warns if it is not.

Power limits (--limits) need root and a driver that allows them (not WSL2). The
original limit is put back at the end, also after Ctrl-C or an error. Stdlib
only, so it runs with the system Python.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FALLBACK_MODEL = "huihui_ai/qwen3.5-abliterated:9b"

SAMPLE_FIELDS = ("power.draw", "clocks.sm", "clocks.mem", "temperature.gpu",
                 "utilization.gpu")
INFO_FIELDS = ("name", "power.limit", "power.default_limit", "power.min_limit",
               "power.max_limit")

GEN_PROMPT = ("Explain in detail how a GPU executes a large language model, from "
              "loading the weights to producing each token. Cover memory "
              "bandwidth, the KV cache, matrix multiplication and quantization. "
              "Write at least 800 words.")


def long_document(variant: int = 0, records: int = 200) -> str:
    """A ~4,000-token document with one clear answer to find. Every line's
    numbers depend on `variant`, so no two runs share more than a few words in
    a row: Ollama can reuse cached work for a matching passage even after a
    different start (it measured 104,000 tokens/s), so changing only the first
    word is not enough."""
    lines = [f"Record {i}: the sensor at station {i} read "
             f"{(i * 37 + variant * 53) % 97} units at "
             f"{(i * 7 + variant) % 24:02d}:{(i * 13 + variant * 17) % 60:02d}, "
             f"status {'nominal' if (i + variant) % 5 else 'check'}."
             for i in range(1, records + 1)]
    return ("Here is a sensor log.\n\n" + "\n".join(lines)
            + "\n\nWhich station had the highest reading? Answer in one sentence.")


WORKLOADS = {
    # name: (prompt builder taking the run number, num_predict or None for --tokens)
    "generation": (lambda n: GEN_PROMPT, None),
    "prompt": (long_document, 32),
}

# Faster than any single GPU reads a prompt into a model this size: a prompt
# run above it was served from Ollama's cache, not measured.
PLAUSIBLE_PROMPT_TPS = 30_000


# ── small helpers ────────────────────────────────────────────────────────────

def die(msg: str, code: int = 1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def dotenv(name: str) -> str:
    """Value of NAME in llm-app/.env, or "". Looks next to this script's folder
    first, then in the folder it is run from, so a copy kept elsewhere (e.g.
    ~/scripts) still finds the stack's settings when run from llm-app/."""
    for env in dict.fromkeys([ROOT / ".env", Path.cwd() / ".env"]):
        if env.is_file():
            for line in env.read_text().splitlines():
                if line.startswith(f"{name}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def parse_limits(text: str) -> list[int]:
    """'170, 150,130' -> [170, 150, 130]; whole watts, no repeats, order kept."""
    out: list[int] = []
    for part in text.split(","):
        part = part.strip().lower().removesuffix("w").strip()
        if not part:
            continue
        try:
            watts = int(float(part))
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number of watts: {part!r}")
        if watts <= 0:
            raise argparse.ArgumentTypeError(f"power limit must be positive: {watts}")
        if watts not in out:
            out.append(watts)
    if not out:
        raise argparse.ArgumentTypeError("no power limits given")
    return out


def num(value: str) -> float | None:
    """An nvidia-smi field as a number; '[N/A]', 'N/A' or blank -> None."""
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        return None


def http_json(url: str, body: dict | None = None, headers: dict | None = None,
              timeout: float = 10) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ── GPU: info, power limit, sampling ─────────────────────────────────────────

def nvidia_smi(*args: str, timeout: float = 15) -> subprocess.CompletedProcess:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True,
                          timeout=timeout)


def gpu_info(gpu: int) -> dict:
    r = nvidia_smi("-i", str(gpu), f"--query-gpu={','.join(INFO_FIELDS)}",
                   "--format=csv,noheader,nounits")
    if r.returncode != 0:
        die(f"nvidia-smi failed: {(r.stderr or r.stdout).strip()}"
            + smi_hint(r.stderr + r.stdout))
    return parse_info(r.stdout)


def smi_hint(text: str) -> str:
    """Advice for the nvidia-smi failures that have a known fix."""
    if "version mismatch" in text.lower():
        return ("\n\nThe NVIDIA driver was updated but the old one is still loaded "
                "(usually an automatic upgrade). Reboot to load the new one. Until "
                "then, a restarted Ollama container cannot use the GPU and runs on "
                "the CPU.")
    return ""


def gpu_share(ps: dict, model: str) -> float | None:
    """Fraction of the loaded model held in VRAM (Ollama's /api/ps), or None."""
    for m in ps.get("models", []):
        if model in (m.get("name"), m.get("model")) and m.get("size"):
            return (m.get("size_vram") or 0) / m["size"]
    return None


def parse_info(line: str) -> dict:
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) != len(INFO_FIELDS):
        raise ValueError(f"unexpected nvidia-smi output: {line!r}")
    return {"name": parts[0], "limit": num(parts[1]), "default": num(parts[2]),
            "min": num(parts[3]), "max": num(parts[4])}


def check_limits(limits: list[int], info: dict) -> None:
    lo, hi = info["min"], info["max"]
    if lo is None or hi is None:
        die("this GPU or driver does not report a power-limit range, so it "
            "cannot be changed (WSL2 and some laptops don't allow it)")
    bad = [w for w in limits if not lo <= w <= hi]
    if bad:
        die(f"{', '.join(f'{w} W' for w in bad)} outside this GPU's range "
            f"{lo:g}-{hi:g} W")


def set_power_limit(gpu: int, watts: float) -> None:
    r = nvidia_smi("-i", str(gpu), "-pl", f"{watts:g}")
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()
                           or f"nvidia-smi -pl exited {r.returncode}")


@dataclass
class Sample:
    t: float
    watts: float | None
    sm_mhz: float | None
    mem_mhz: float | None
    temp_c: float | None
    util: float | None


def parse_sample(line: str, t: float) -> Sample | None:
    parts = line.strip().split(",")
    if len(parts) != len(SAMPLE_FIELDS):
        return None
    vals = [num(p) for p in parts]
    if all(v is None for v in vals):
        return None
    return Sample(t, *vals)


class Sampler:
    """One `nvidia-smi -lms 200` process for the whole run, read on a thread."""

    def __init__(self, gpu: int, period_ms: int = 200):
        self.samples: list[Sample] = []
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            ["nvidia-smi", "-i", str(gpu), f"--query-gpu={','.join(SAMPLE_FIELDS)}",
             "--format=csv,noheader,nounits", f"-lms={period_ms}"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        for line in self._proc.stdout:
            s = parse_sample(line, time.monotonic())
            if s:
                with self._lock:
                    self.samples.append(s)

    def window(self, t0: float, t1: float) -> list[Sample]:
        with self._lock:
            return [s for s in self.samples if t0 <= s.t <= t1]

    def stop(self):
        self._proc.terminate()
        try:
            self._proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._proc.kill()


def summarize_power(samples: list[Sample]) -> dict:
    def avg(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.fmean(xs), 1) if xs else None

    def peak(xs):
        xs = [x for x in xs if x is not None]
        return round(max(xs), 1) if xs else None

    return {"avg_w": avg(s.watts for s in samples),
            "peak_w": peak(s.watts for s in samples),
            "sm_mhz": avg(s.sm_mhz for s in samples),
            "mem_mhz": avg(s.mem_mhz for s in samples),
            "max_temp_c": peak(s.temp_c for s in samples),
            "samples": len(samples)}


# ── Ollama ───────────────────────────────────────────────────────────────────

def resolve_model(arg: str | None, api_url: str) -> tuple[str, str]:
    """(model, where it came from): --model, else the stack's active model, else
    DEFAULT_MODEL in .env, else the documented default."""
    if arg:
        return arg, "--model"
    key = os.getenv("LLM_API_KEY") or dotenv("API_KEY")
    if key:
        try:
            s = http_json(f"{api_url}/v1/settings",
                          headers={"Authorization": f"Bearer {key}"}, timeout=5)
            if s.get("default_model"):
                return s["default_model"], "the stack's active model"
        except (urllib.error.URLError, OSError, ValueError):
            pass
    if dotenv("DEFAULT_MODEL"):
        return dotenv("DEFAULT_MODEL"), "DEFAULT_MODEL in .env"
    return FALLBACK_MODEL, "built-in default"


def installed(models: list[dict], name: str) -> bool:
    names = {m.get("name") for m in models} | {m.get("model") for m in models}
    return name in names or f"{name}:latest" in names


def chat(url: str, model: str, prompt: str, num_predict: int, num_ctx: int | None,
         timeout: float) -> dict:
    options = {"temperature": 0, "seed": 42, "num_predict": num_predict}
    if num_ctx:
        options["num_ctx"] = num_ctx
    return http_json(f"{url}/api/chat", {
        "model": model, "stream": False, "think": False, "options": options,
        "messages": [{"role": "user", "content": prompt}],
    }, timeout=timeout)


def speeds(resp: dict) -> dict:
    """Tokens/s from Ollama's own timings (nanoseconds), not wall-clock time."""
    def rate(count, ns):
        return round(count / (ns / 1e9), 2) if count and ns else None

    return {"gen_tokens": resp.get("eval_count") or 0,
            "gen_tps": rate(resp.get("eval_count"), resp.get("eval_duration")),
            "prompt_tokens": resp.get("prompt_eval_count") or 0,
            "prompt_tps": rate(resp.get("prompt_eval_count"),
                               resp.get("prompt_eval_duration")),
            "gen_s": round((resp.get("eval_duration") or 0) / 1e9, 2),
            "prompt_s": round((resp.get("prompt_eval_duration") or 0) / 1e9, 2),
            "load_s": round((resp.get("load_duration") or 0) / 1e9, 2)}


# ── the benchmark ────────────────────────────────────────────────────────────

@dataclass
class Run:
    workload: str
    limit_w: float | None
    speed: dict
    power: dict

    @property
    def tps(self) -> float | None:
        return self.speed["gen_tps" if self.workload == "generation" else "prompt_tps"]

    @property
    def cached(self) -> bool:
        """A prompt run too fast to be real: Ollama reused earlier work."""
        return (self.workload == "prompt" and self.tps is not None
                and self.tps > PLAUSIBLE_PROMPT_TPS)

    @property
    def joules_per_token(self) -> float | None:
        if self.workload != "generation" or not self.tps or not self.power["avg_w"]:
            return None
        return round(self.power["avg_w"] / self.tps, 2)


@dataclass
class Step:
    limit_w: float | None
    runs: list[Run] = field(default_factory=list)

    def of(self, workload: str) -> list[Run]:
        return [r for r in self.runs if r.workload == workload]


def median(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def step_summary(step: Step) -> dict:
    gen = step.of("generation")
    pre = [r for r in step.of("prompt") if not r.cached]
    return {
        "limit_w": step.limit_w,
        "gen_tps": median(r.tps for r in gen),
        "gen_tps_min": min((r.tps for r in gen if r.tps), default=None),
        "gen_tps_max": max((r.tps for r in gen if r.tps), default=None),
        "prompt_tps": median(r.tps for r in pre),
        "gen_avg_w": median(r.power["avg_w"] for r in gen),
        "gen_peak_w": max((r.power["peak_w"] for r in gen if r.power["peak_w"]),
                          default=None),
        "prompt_avg_w": median(r.power["avg_w"] for r in pre),
        "sm_mhz": median(r.power["sm_mhz"] for r in gen),
        "mem_mhz": median(r.power["mem_mhz"] for r in gen),
        "max_temp_c": max((r.power["max_temp_c"] for r in step.runs
                           if r.power["max_temp_c"]), default=None),
        "j_per_token": median(r.joules_per_token for r in gen),
        "prompt_cached": sum(r.cached for r in step.of("prompt")),
    }


def fmt(x, unit: str = "", nd: int = 1) -> str:
    return "—" if x is None else f"{x:.{nd}f}{unit}"


def table(summaries: list[dict]) -> str:
    head = ["limit", "gen tok/s", "range", "vs first", "prompt tok/s",
            "gen W", "peak W", "J/token", "SM MHz", "mem MHz", "max °C"]
    base = summaries[0]["gen_tps"] if summaries else None
    rows = []
    for s in summaries:
        vs = ("—" if not (base and s["gen_tps"])
              else f"{(s['gen_tps'] / base - 1) * 100:+.1f}%")
        rows.append([
            "current" if s["limit_w"] is None else f"{s['limit_w']:g} W",
            fmt(s["gen_tps"]),
            "—" if s["gen_tps_min"] is None
            else f"{s['gen_tps_min']:.1f}-{s['gen_tps_max']:.1f}",
            vs, fmt(s["prompt_tps"], nd=0), fmt(s["gen_avg_w"]), fmt(s["gen_peak_w"]),
            fmt(s["j_per_token"], nd=2), fmt(s["sm_mhz"], nd=0),
            fmt(s["mem_mhz"], nd=0), fmt(s["max_temp_c"], nd=0)])
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    line = lambda r: "  ".join(c.rjust(w) for c, w in zip(r, widths))  # noqa: E731
    return "\n".join([line(head), line(["-" * w for w in widths]), *map(line, rows)])


class Bench:
    def __init__(self, args, model: str, sampler: Sampler | None):
        self.a, self.model, self.sampler = args, model, sampler
        self.counter = 0

    def request(self, workload: str, limit_w: float | None) -> Run:
        build, fixed = WORKLOADS[workload]
        self.counter += 1
        # A different first word each time: Ollama reuses the KV cache for a
        # repeated prefix, which would make every prompt run after the first
        # look faster than it is.
        prompt = f"Run {self.counter}. {build(self.counter)}"
        t0 = time.monotonic()
        resp = chat(self.a.url, self.model, prompt, fixed or self.a.tokens,
                    self.a.num_ctx, self.a.timeout)
        t1 = time.monotonic()
        power = (summarize_power(self.sampler.window(t0, t1)) if self.sampler
                 else summarize_power([]))
        return Run(workload, limit_w, speeds(resp), power)

    def step(self, limit_w: float | None) -> Step:
        step = Step(limit_w)
        # Warm-up at this limit: clocks and temperature settle, and its numbers
        # are thrown away.
        self.request("generation", limit_w)
        for i in range(self.a.runs):
            for wl in WORKLOADS:
                r = self.request(wl, limit_w)
                step.runs.append(r)
                print(f"    run {i + 1}/{self.a.runs} {wl:<10} "
                      f"{fmt(r.tps, ' tok/s'):>12}  {fmt(r.power['avg_w'], ' W'):>8}"
                      + ("  (cached: not counted)" if r.cached else ""),
                      flush=True)
        return step


def idle_check(sampler: Sampler, seconds: float = 3.0) -> float | None:
    t0 = time.monotonic()
    time.sleep(seconds)
    utils = [s.util for s in sampler.window(t0, time.monotonic()) if s.util is not None]
    return statistics.fmean(utils) if utils else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[2:]))
    ap.add_argument("--url", default=os.getenv("OLLAMA_URL", "http://localhost:11434"),
                    help="Ollama (default: %(default)s)")
    ap.add_argument("--api-url", default="http://localhost:8030",
                    help="llm-api, only to read the active model (default: %(default)s)")
    ap.add_argument("--model", help="model tag (default: the stack's active model)")
    ap.add_argument("--limits", type=parse_limits,
                    help="power limits in watts to compare, e.g. 170,150,130 (needs root)")
    ap.add_argument("--runs", type=int, default=3, help="runs per workload and limit "
                    "(default: %(default)s; the median is reported)")
    ap.add_argument("--tokens", type=int, default=512,
                    help="answer length for the generation workload (default: %(default)s)")
    ap.add_argument("--num-ctx", type=int,
                    help="context size (default: the server's; another value reloads the model)")
    ap.add_argument("--gpu", type=int, default=0, help="nvidia-smi GPU index (default: 0)")
    ap.add_argument("--no-power", action="store_true",
                    help="don't use nvidia-smi (speed only)")
    ap.add_argument("--settle", type=float, default=5.0,
                    help="seconds to wait after changing the power limit (default: %(default)s)")
    ap.add_argument("--timeout", type=float, default=600, help="seconds per request")
    ap.add_argument("--label", default="", help="a name for this run, kept in --json")
    ap.add_argument("--json", type=Path, help="also write the results here")
    a = ap.parse_args(argv)
    if a.runs < 1 or a.tokens < 1:
        ap.error("--runs and --tokens must be at least 1")
    if a.limits and a.no_power:
        ap.error("--limits needs nvidia-smi; drop --no-power")
    a.url = a.url.rstrip("/")
    a.api_url = a.api_url.rstrip("/")

    # Ollama and the model
    try:
        version = http_json(f"{a.url}/api/version", timeout=5).get("version", "?")
        models = http_json(f"{a.url}/api/tags", timeout=10).get("models", [])
    except (urllib.error.URLError, OSError, ValueError) as e:
        die(f"Ollama not reachable at {a.url} ({e}). Is the stack up?")
    model, source = resolve_model(a.model, a.api_url)
    if not installed(models, model):
        die(f"model {model!r} ({source}) is not installed in Ollama")

    # The GPU
    info, sampler = None, None
    if not a.no_power:
        if not shutil.which("nvidia-smi"):
            die("nvidia-smi not found; run on the GPU machine, or pass --no-power")
        info = gpu_info(a.gpu)
        if a.limits:
            check_limits(a.limits, info)
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                die("changing the power limit needs root: run it with sudo")
        sampler = Sampler(a.gpu)

    print(f"Ollama {version} at {a.url}")
    print(f"model  {model} ({source})")
    if info:
        print(f"GPU    {info['name']}: limit {fmt(info['limit'], ' W', 0)} "
              f"(default {fmt(info['default'], ' W', 0)}, "
              f"range {fmt(info['min'], '', 0)}-{fmt(info['max'], ' W', 0)})")
    print(f"runs   {a.runs} × generation ({a.tokens} tokens) + prompt (~4k tokens)"
          + (f" at {', '.join(f'{w} W' for w in a.limits)}" if a.limits else ""))
    print()

    original = info["limit"] if info else None
    changed = False
    # Ctrl-C already raises; make `kill` do the same, so the limit is put back.
    old_term = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    steps: list[Step] = []
    try:
        if sampler:
            util = idle_check(sampler)
            if util is not None and util > 10:
                print(f"warning: the GPU was {util:.0f}% busy before starting; "
                      "something else (a routine, chat, refine) is using it, "
                      "so results may be low and uneven\n")

        bench = Bench(a, model, sampler)
        first = bench.request("generation", None)
        print(f"loaded ({first.speed['load_s']:.1f} s to load the model)")
        try:
            share = gpu_share(http_json(f"{a.url}/api/ps", timeout=5), model)
        except (urllib.error.URLError, OSError, ValueError):
            share = None
        if share is not None and share < 0.99:
            print(f"warning: only {share:.0%} of the model is on the GPU; the rest "
                  "runs on the CPU, so these numbers are not the GPU's. Check "
                  "`docker logs ollama` for CUDA errors, or other models using VRAM.")
        print()

        for limit in a.limits or [None]:
            if limit is not None:
                set_power_limit(a.gpu, limit)
                changed = True
                time.sleep(a.settle)
            print(f"  {'current limit' if limit is None else f'{limit} W'}:")
            steps.append(bench.step(limit))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
    except (urllib.error.URLError, OSError, RuntimeError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
    finally:
        if changed and original is not None:
            try:
                set_power_limit(a.gpu, original)
                print(f"\npower limit restored to {original:g} W")
            except Exception as e:  # noqa: BLE001 - must be reported, not raised
                print(f"\nWARNING: could not restore the power limit to "
                      f"{original:g} W: {e}\n  run: sudo nvidia-smi -i {a.gpu} "
                      f"-pl {original:g}", file=sys.stderr)
        if sampler:
            sampler.stop()
        signal.signal(signal.SIGTERM, old_term)

    steps = [s for s in steps if s.runs]
    if not steps:
        return 1
    summaries = [step_summary(s) for s in steps]
    print()
    print(table(summaries))
    print("\ngen = generation speed (chat); prompt = reading a long prompt. "
          "J/token = average watts ÷ tokens/s while generating (lower is better).")
    cached = sum(s["prompt_cached"] for s in summaries)
    if cached:
        print(f"\nwarning: {cached} prompt run(s) were faster than "
              f"{PLAUSIBLE_PROMPT_TPS:,} tokens/s, so Ollama reused cached work "
              "instead of reading the prompt; they are left out of 'prompt tok/s'.")

    if a.json:
        out = {"label": a.label, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "model": model, "ollama": version, "gpu": info,
               "tokens": a.tokens, "runs": a.runs, "summary": summaries,
               "detail": [asdict(r) for s in steps for r in s.runs]}
        a.json.write_text(json.dumps(out, indent=2))
        print(f"\nresults written to {a.json}")
    return 0 if len(steps) == len(a.limits or [None]) else 1


if __name__ == "__main__":
    sys.exit(main())
