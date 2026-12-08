"""Offline tests for `scripts/gpu_bench.py`: parsing nvidia-smi, the speed
numbers taken from Ollama's timings, and that a changed power limit is always
put back. Ollama is a local fake server; nvidia-smi is stubbed."""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gpu_bench as gb  # noqa: E402

MODEL = "test-model:9b"


# ── a fake Ollama ────────────────────────────────────────────────────────────

class FakeOllama:
    def __init__(self, fail_after: int | None = None):
        self.requests: list[dict] = []
        self.fail_after = fail_after
        self.vram = 100
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/ps":
                    self._send(200, {"models": [{"name": MODEL, "model": MODEL,
                                                 "size": 100, "size_vram": fake.vram}]})
                elif self.path == "/api/version":
                    self._send(200, {"version": "0.0-test"})
                elif self.path == "/api/tags":
                    self._send(200, {"models": [{"name": MODEL, "model": MODEL}]})
                else:
                    self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                if fake.fail_after is not None and len(fake.requests) > fake.fail_after:
                    self._send(500, {"error": "boom"})
                    return
                n = body["options"]["num_predict"]
                self._send(200, {"message": {"content": "x"}, "eval_count": n,
                                 "eval_duration": int(n / 50 * 1e9),
                                 "prompt_eval_count": 4000,
                                 "prompt_eval_duration": int(4000 / 1000 * 1e9),
                                 "load_duration": int(2e9)})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def ollama():
    f = FakeOllama()
    yield f
    f.close()


# ── parsing ──────────────────────────────────────────────────────────────────

def test_limits_are_parsed_in_order_without_repeats():
    assert gb.parse_limits("170, 150W,130,150") == [170, 150, 130]
    for bad in ("", "abc", "0", "-5"):
        with pytest.raises(argparse.ArgumentTypeError):
            gb.parse_limits(bad)


def test_samples_tolerate_missing_values():
    s = gb.parse_sample("112.45, 1882, 7501, 63, 97\n", 1.0)
    assert (s.watts, s.sm_mhz, s.mem_mhz, s.temp_c, s.util) == (112.45, 1882, 7501, 63, 97)
    s = gb.parse_sample("[N/A], 1882, 7501, 63, 97", 1.0)
    assert s.watts is None and s.sm_mhz == 1882
    assert gb.parse_sample("[N/A], [N/A], [N/A], [N/A], [N/A]", 1.0) is None
    assert gb.parse_sample("garbage", 1.0) is None


def test_gpu_info_and_range_check():
    info = gb.parse_info("NVIDIA GeForce RTX 3060, 170.00, 170.00, 100.00, 212.00")
    assert info == {"name": "NVIDIA GeForce RTX 3060", "limit": 170, "default": 170,
                    "min": 100, "max": 212}
    gb.check_limits([100, 170, 212], info)
    with pytest.raises(SystemExit):
        gb.check_limits([90], info)
    with pytest.raises(SystemExit):  # WSL2 reports no range
        gb.check_limits([150], {**info, "min": None, "max": None})


def test_power_summary_ignores_missing_samples():
    s = [gb.Sample(0, 100, 1800, 7500, 60, 90), gb.Sample(1, None, 1900, 7500, 65, 95),
         gb.Sample(2, 120, None, 7500, 62, 99)]
    p = gb.summarize_power(s)
    assert p["avg_w"] == 110 and p["peak_w"] == 120 and p["sm_mhz"] == 1850
    assert p["max_temp_c"] == 65 and p["samples"] == 3
    assert gb.summarize_power([])["avg_w"] is None


def test_speeds_come_from_ollamas_timings():
    s = gb.speeds({"eval_count": 500, "eval_duration": 10e9,
                   "prompt_eval_count": 4000, "prompt_eval_duration": 2e9,
                   "load_duration": 3e9})
    assert s["gen_tps"] == 50 and s["prompt_tps"] == 2000 and s["load_s"] == 3
    assert gb.speeds({})["gen_tps"] is None  # no division by zero


def test_joules_per_token_only_for_generation():
    run = gb.Run("generation", 150, {"gen_tps": 50.0}, {"avg_w": 125.0})
    assert run.joules_per_token == 2.5
    assert gb.Run("prompt", 150, {"prompt_tps": 900.0}, {"avg_w": 160.0}).joules_per_token is None
    assert gb.Run("generation", 150, {"gen_tps": 50.0}, {"avg_w": None}).joules_per_token is None


def test_table_compares_to_the_first_limit():
    def summ(limit, tps):
        return {"prompt_cached": 0, "limit_w": limit, "gen_tps": tps, "gen_tps_min": tps, "gen_tps_max": tps,
                "prompt_tps": 1000, "gen_avg_w": 100, "gen_peak_w": 110,
                "j_per_token": 2, "sm_mhz": 1800, "mem_mhz": 7500, "max_temp_c": 60}
    out = gb.table([summ(170, 50.0), summ(130, 45.0)])
    assert "170 W" in out and "-10.0%" in out and "+0.0%" in out


def test_long_document_is_deterministic_and_long():
    doc = gb.long_document(3)
    assert doc == gb.long_document(3)
    assert len(doc.split()) > 2500  # roughly 4k tokens


def test_every_line_differs_between_runs():
    """No passage repeats from one run to the next, so Ollama has nothing to reuse."""
    for a, b in [(1, 2), (3, 5), (7, 70)]:
        la = gb.long_document(a).splitlines()[2:-2]
        lb = gb.long_document(b).splitlines()[2:-2]
        assert len(la) == len(lb) == 200
        assert all(x != y for x, y in zip(la, lb))
        assert not set(la) & set(lb)


def test_cached_prompt_runs_are_left_out():
    def prompt_run(tps):
        return gb.Run("prompt", 170, {"prompt_tps": tps}, gb.summarize_power([]))
    step = gb.Step(170, [prompt_run(1700.0), prompt_run(104_000.0), prompt_run(1710.0)])
    s = gb.step_summary(step)
    assert s["prompt_tps"] == 1705 and s["prompt_cached"] == 1
    assert not gb.Run("generation", 170, {"gen_tps": 99_999.0}, {}).cached


def test_model_comes_from_the_flag_first():
    assert gb.resolve_model("x:1b", "http://127.0.0.1:9") == ("x:1b", "--model")


def test_installed_accepts_latest_suffix():
    assert gb.installed([{"name": "foo:latest"}], "foo")
    assert not gb.installed([{"name": "foo:latest"}], "bar")


# ── end to end ───────────────────────────────────────────────────────────────

def test_speed_only_run_against_ollama(ollama, tmp_path, capsys):
    out = tmp_path / "r.json"
    rc = gb.main(["--url", ollama.url, "--model", MODEL, "--no-power", "--runs", "2",
                  "--tokens", "100", "--json", str(out), "--label", "base"])
    assert rc == 0
    # load + warm-up + 2 runs × 2 workloads
    assert len(ollama.requests) == 6
    for req in ollama.requests:
        assert req["think"] is False and req["stream"] is False
        assert req["options"]["temperature"] == 0 and "num_ctx" not in req["options"]
    prompts = [r["messages"][0]["content"] for r in ollama.requests]
    assert len(set(prompts)) == len(prompts), "every prompt must start differently"
    docs = [p.splitlines()[5] for p in prompts if "sensor log" in p]
    assert len(docs) == 2 and docs[0] != docs[1], "documents must differ inside"
    data = json.loads(out.read_text())
    assert data["label"] == "base" and data["summary"][0]["gen_tps"] == 50
    assert data["summary"][0]["prompt_tps"] == 1000
    assert "gen tok/s" in capsys.readouterr().out


def test_num_ctx_is_sent_only_when_asked(ollama):
    gb.main(["--url", ollama.url, "--model", MODEL, "--no-power", "--runs", "1",
             "--num-ctx", "4096"])
    assert all(r["options"]["num_ctx"] == 4096 for r in ollama.requests)


def test_missing_model_stops_before_any_request(ollama):
    with pytest.raises(SystemExit):
        gb.main(["--url", ollama.url, "--model", "absent:1b", "--no-power"])
    assert ollama.requests == []


def test_unreachable_ollama_is_a_clear_error():
    with pytest.raises(SystemExit):
        gb.main(["--url", "http://127.0.0.1:9", "--model", MODEL, "--no-power"])


# ── power limits: always put back ────────────────────────────────────────────

class FakeGPU:
    """Stands in for nvidia-smi: info queries and -pl, recording each limit."""

    def __init__(self, fail_on: float | None = None):
        self.limit = 170.0
        self.history: list[float] = []
        self.fail_on = fail_on

    def __call__(self, *args, timeout=15):
        if "-pl" in args:
            watts = float(args[args.index("-pl") + 1])
            if watts == self.fail_on:
                return SimpleNamespace(returncode=1, stdout="", stderr="not allowed")
            self.limit = watts
            self.history.append(watts)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(
            returncode=0, stderr="",
            stdout=f"NVIDIA GeForce RTX 3060, {self.limit:.2f}, 170.00, 100.00, 212.00\n")


class FakeSampler:
    def __init__(self, gpu):
        self.stopped = False

    def window(self, t0, t1):
        return [gb.Sample(t0, 120.0, 1800, 7500, 60, 5)]

    def stop(self):
        self.stopped = True


@pytest.fixture
def gpu(monkeypatch):
    fake = FakeGPU()
    monkeypatch.setattr(gb, "nvidia_smi", fake)
    monkeypatch.setattr(gb, "Sampler", FakeSampler)
    monkeypatch.setattr(gb.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gb.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(gb, "idle_check", lambda s: 0.0)
    monkeypatch.setattr(gb.time, "sleep", lambda s: None)
    return fake


def test_each_limit_is_measured_then_the_original_restored(ollama, gpu, tmp_path):
    out = tmp_path / "r.json"
    rc = gb.main(["--url", ollama.url, "--model", MODEL, "--limits", "150,130",
                  "--runs", "1", "--json", str(out)])
    assert rc == 0
    assert gpu.history == [150, 130, 170] and gpu.limit == 170
    summ = json.loads(out.read_text())["summary"]
    assert [s["limit_w"] for s in summ] == [150, 130]
    assert summ[0]["gen_avg_w"] == 120 and summ[0]["j_per_token"] == 2.4


def test_limit_restored_when_ollama_fails_midway(gpu):
    f = FakeOllama(fail_after=4)  # load, then dies during the first limit
    try:
        rc = gb.main(["--url", f.url, "--model", MODEL, "--limits", "150,130",
                      "--runs", "2"])
    finally:
        f.close()
    assert rc == 1
    assert gpu.limit == 170 and gpu.history[-1] == 170


def test_limit_restored_after_ctrl_c(ollama, gpu, monkeypatch):
    real = gb.Bench.step

    def interrupt(self, limit):
        if limit == 130:
            raise KeyboardInterrupt
        return real(self, limit)

    monkeypatch.setattr(gb.Bench, "step", interrupt)
    rc = gb.main(["--url", ollama.url, "--model", MODEL, "--limits", "150,130",
                  "--runs", "1"])
    assert rc == 1  # only the first limit finished
    assert gpu.history == [150, 130, 170]


def test_failed_restore_tells_the_user_the_command(ollama, gpu, capsys):
    gpu.fail_on = 170.0
    gb.main(["--url", ollama.url, "--model", MODEL, "--limits", "150", "--runs", "1"])
    err = capsys.readouterr().err
    assert "could not restore" in err and "nvidia-smi -i 0 -pl 170" in err


def test_a_refused_limit_changes_nothing(ollama, gpu):
    gpu.fail_on = 150.0
    rc = gb.main(["--url", ollama.url, "--model", MODEL, "--limits", "150", "--runs", "1"])
    assert rc == 1 and gpu.history == [] and gpu.limit == 170


def test_limits_need_root(ollama, gpu, monkeypatch):
    monkeypatch.setattr(gb.os, "geteuid", lambda: 1000, raising=False)
    with pytest.raises(SystemExit):
        gb.main(["--url", ollama.url, "--model", MODEL, "--limits", "150"])
    assert gpu.history == [] and ollama.requests == []


def test_out_of_range_limit_is_refused_before_anything_runs(ollama, gpu):
    with pytest.raises(SystemExit):
        gb.main(["--url", ollama.url, "--model", MODEL, "--limits", "250"])
    assert gpu.history == [] and ollama.requests == []


# ── things that make the numbers wrong ──────────────────────────────────────

def test_driver_mismatch_says_reboot(monkeypatch, capsys):
    monkeypatch.setattr(gb, "nvidia_smi", lambda *a, **k: SimpleNamespace(
        returncode=18, stdout="Failed to initialize NVML: Driver/library version "
        "mismatch\nNVML library version: 595.112", stderr=""))
    with pytest.raises(SystemExit):
        gb.gpu_info(0)
    assert "Reboot" in capsys.readouterr().err


def test_gpu_share_from_ollama_ps():
    ps = {"models": [{"name": MODEL, "model": MODEL, "size": 200, "size_vram": 50}]}
    assert gb.gpu_share(ps, MODEL) == 0.25
    assert gb.gpu_share(ps, "other:1b") is None
    assert gb.gpu_share({"models": [{"name": MODEL, "size": 200}]}, MODEL) == 0


def test_model_partly_on_cpu_is_warned(ollama, capsys):
    ollama.vram = 40
    gb.main(["--url", ollama.url, "--model", MODEL, "--no-power", "--runs", "1"])
    assert "only 40% of the model is on the GPU" in capsys.readouterr().out


def test_model_fully_on_gpu_is_not_warned(ollama, capsys):
    gb.main(["--url", ollama.url, "--model", MODEL, "--no-power", "--runs", "1"])
    assert "on the GPU" not in capsys.readouterr().out


def test_env_is_found_from_the_folder_it_runs_in(tmp_path, monkeypatch):
    elsewhere = tmp_path / "scripts"
    elsewhere.mkdir()
    stack = tmp_path / "llm-app"
    stack.mkdir()
    (stack / ".env").write_text('API_KEY=k\nDEFAULT_MODEL="mine:7b"\n')
    monkeypatch.setattr(gb, "ROOT", tmp_path / "nowhere")
    monkeypatch.chdir(stack)
    assert gb.dotenv("DEFAULT_MODEL") == "mine:7b"
    monkeypatch.chdir(elsewhere)
    assert gb.dotenv("DEFAULT_MODEL") == ""
