#!/usr/bin/env python3
"""
Workload Generator — runs inside a Multipass VM.
Simulates realistic data-center workload patterns with aggressive resource pressure:
  - compute-intensive  (CPU burn — all cores)
  - data-intensive     (disk I/O + memory)
  - balanced           (mixed)
  - idle               (cool-down)
  - spike              (maximum stress — all subsystems)

Usage (inside VM):
  python3 workload_generator.py --mode compute --duration 60 --intensity 0.95
"""
import argparse
import hashlib
import math
import os
import random
import signal
import socket
import sys
import tempfile
import threading
import time
import multiprocessing

# ── helpers ───────────────────────────────────────────────────────────────────

def cpu_burn(stop_event: threading.Event, intensity: float = 1.0):
    """
    Burn CPU at *intensity* fraction (0-1).
    Uses a mix of float math, integer work, and hash computation
    so the CPU's branch predictor and FPU are both saturated.
    Cycle time shortened to 10ms for tighter duty cycle control.
    """
    cycle_s = 0.01                      # was 0.05 — 5x tighter granularity
    work_s  = cycle_s * min(intensity, 1.0)
    rest_s  = cycle_s - work_s

    # pre-allocate some data so cache pressure is real
    data = bytearray(random.randint(8192, 32768))

    while not stop_event.is_set():
        end = time.perf_counter() + work_s
        while time.perf_counter() < end:
            # mix of FP, integer, and memory work
            x = math.sqrt(random.random()) * math.pi
            _ = int(x * 1_000_000) ^ 0xDEADBEEF
            data[random.randint(0, len(data) - 1)] ^= 0xFF
        if rest_s > 1e-4:
            time.sleep(rest_s)


def cpu_burn_hash(stop_event: threading.Event):
    """
    Pure crypto hash burn — saturates integer pipelines differently
    from float math. Run alongside cpu_burn for broader CPU pressure.
    """
    payload = os.urandom(4096)
    while not stop_event.is_set():
        # chain SHA-256 to prevent the compiler optimising it away
        h = payload
        for _ in range(500):
            h = hashlib.sha256(h).digest()


def disk_burn(stop_event: threading.Event, chunk_kb: int = 2048):
    """
    Write-then-read temp files with fsync to bypass OS write cache.
    chunk_kb raised from 512 → 2048 KB for measurable I/O wait.
    Uses multiple files in a round-robin so the FS stays busy.
    """
    tmp  = tempfile.mkdtemp()
    n    = 4
    paths = [os.path.join(tmp, f"wl_{i}.bin") for i in range(n)]
    data  = os.urandom(chunk_kb * 1024)
    idx   = 0

    while not stop_event.is_set():
        path = paths[idx % n]
        idx += 1
        try:
            with open(path, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())          # force to disk
            with open(path, "rb") as f:
                _ = f.read()
        except OSError:
            pass
        # no sleep — run flat out


def mem_pressure(stop_event: threading.Event, mb: int = 256):
    """
    Allocate a large buffer and actively thrash it so the kernel
    can't quietly swap or balloon it away.
    mb raised to 256 default; spike uses 768 MB.
    """
    size = mb * 1024 * 1024
    buf  = bytearray(size)

    # initial fill so pages are actually allocated (not just reserved)
    for i in range(0, size, 4096):
        buf[i] = 0xAB

    stride = 4096
    while not stop_event.is_set():
        # sequential pass
        for i in range(0, size, stride):
            buf[i] = (buf[i] + 1) % 256
        # random-access pass — defeats prefetcher, creates real cache misses
        indices = random.sample(range(0, size // stride), min(2048, size // stride))
        for i in indices:
            buf[i * stride] ^= 0x55
        time.sleep(0.05)


def net_loopback(stop_event: threading.Event):
    """
    Higher-throughput loopback: larger payloads, faster loop,
    multiple concurrent client connections.
    """
    try:
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(16)
    except OSError:
        return

    def _server():
        srv.settimeout(1.0)
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
                def _handle(c=conn):
                    try:
                        c.settimeout(0.5)
                        while True:
                            d = c.recv(65536)
                            if not d:
                                break
                            c.sendall(d)
                    except Exception:
                        pass
                    finally:
                        c.close()
                threading.Thread(target=_handle, daemon=True).start()
            except socket.timeout:
                pass
        srv.close()

    def _client():
        payload = os.urandom(32768)         # 32 KB per send (was 1 KB)
        while not stop_event.is_set():
            try:
                c = socket.create_connection(("127.0.0.1", port), timeout=1)
                with c:
                    for _ in range(20):     # 20 bursts per connection
                        c.sendall(payload)
                        c.recv(65536)
            except Exception:
                pass
            time.sleep(0.002)               # near-continuous

    threading.Thread(target=_server, daemon=True).start()
    for _ in range(3):                      # 3 concurrent clients
        threading.Thread(target=_client, daemon=True).start()


# ── auto-detect core count ────────────────────────────────────────────────────

def _n_cores() -> int:
    try:
        return multiprocessing.cpu_count()
    except Exception:
        return 2


N_CORES = _n_cores()


# ── mode definitions ──────────────────────────────────────────────────────────
#
#  cpu_threads   — how many cpu_burn threads (set to N_CORES for full saturation)
#  hash_threads  — additional SHA-256 burner threads
#  cpu_intensity — duty cycle 0-1 for each cpu_burn thread
#  disk          — enable disk_burn
#  mem_mb        — bytes held + thrashed in mem_pressure
#  net           — enable net_loopback

MODES = {
    "compute": {
        "cpu_threads":   N_CORES,       # was 2, now fills every vCPU
        "hash_threads":  N_CORES,       # NEW: crypto burn on top
        "cpu_intensity": 0.98,          # was 0.9
        "disk":          False,
        "mem_mb":        128,
        "net":           False,
        "description":   f"Compute-intensive: {N_CORES} FP threads + {N_CORES} hash threads @ 98%",
    },
    "data": {
        "cpu_threads":   max(1, N_CORES // 2),
        "hash_threads":  0,
        "cpu_intensity": 0.4,
        "disk":          True,          # 2 MB chunks, fsync, 4 files
        "mem_mb":        384,           # was 256
        "net":           True,
        "description":   "Data-intensive: heavy disk I/O + 384 MB mem thrash + network",
    },
    "balanced": {
        "cpu_threads":   N_CORES,
        "hash_threads":  max(1, N_CORES // 2),
        "cpu_intensity": 0.70,          # was 0.55
        "disk":          True,
        "mem_mb":        256,           # was 128
        "net":           True,
        "description":   f"Balanced: {N_CORES} CPU threads @ 70% + disk + 256 MB mem + net",
    },
    "idle": {
        "cpu_threads":   0,
        "hash_threads":  0,
        "cpu_intensity": 0.0,
        "disk":          False,
        "mem_mb":        16,
        "net":           False,
        "description":   "Idle: minimal resource usage",
    },
    "spike": {
        "cpu_threads":   N_CORES,
        "hash_threads":  N_CORES * 2,   # 2x hash threads for extra integer pressure
        "cpu_intensity": 1.0,           # no rest at all
        "disk":          True,
        "mem_mb":        min(768, 512),  # cap at 512 MB to avoid OOM on small VMs
        "net":           True,
        "description":   f"Spike: {N_CORES} FP + {N_CORES*2} hash @ 100% + disk + 512 MB mem + net",
    },
}


# ── runner ────────────────────────────────────────────────────────────────────

def run_workload(mode: str, duration: float, intensity_override: float | None):
    cfg = MODES[mode]
    eff_intensity = intensity_override if intensity_override is not None else cfg["cpu_intensity"]

    print(f"[workload_generator] mode={mode}  duration={duration}s  "
          f"intensity={eff_intensity:.2f}  cores={N_CORES}")
    print(f"  {cfg['description']}")

    stop    = threading.Event()
    threads = []

    # ── CPU float burn ──
    for i in range(cfg["cpu_threads"]):
        t = threading.Thread(target=cpu_burn, args=(stop, eff_intensity), daemon=True,
                             name=f"cpu-burn-{i}")
        t.start()
        threads.append(t)

    # ── CPU hash burn ──
    for i in range(cfg.get("hash_threads", 0)):
        t = threading.Thread(target=cpu_burn_hash, args=(stop,), daemon=True,
                             name=f"cpu-hash-{i}")
        t.start()
        threads.append(t)

    # ── Memory ──
    if cfg["mem_mb"] > 0:
        t = threading.Thread(target=mem_pressure, args=(stop, cfg["mem_mb"]), daemon=True,
                             name="mem-pressure")
        t.start()
        threads.append(t)

    # ── Disk ──
    if cfg["disk"]:
        for i in range(2):              # two parallel disk writers
            t = threading.Thread(target=disk_burn, args=(stop,), daemon=True,
                                 name=f"disk-burn-{i}")
            t.start()
            threads.append(t)

    # ── Network ──
    if cfg["net"]:
        net_loopback(stop)

    # ── signal handling ──
    def _handle_sig(sig, frame):
        print("\n[workload_generator] Signal received — shutting down.")
        stop.set()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    # ── progress heartbeat ──
    start_ts = time.time()
    try:
        while not stop.is_set():
            elapsed = time.time() - start_ts
            if elapsed >= duration:
                break
            remaining = duration - elapsed
            print(f"  [+{elapsed:5.0f}s]  running…  ({remaining:.0f}s left)", flush=True)
            time.sleep(min(10, remaining))
    except KeyboardInterrupt:
        pass

    stop.set()
    for t in threads:
        t.join(timeout=2)
    print("[workload_generator] Done.")


# ── scenario runner ───────────────────────────────────────────────────────────

def run_scenario(scenario: str, total_duration: float):
    SCENARIOS = {
        "ramp":     [("idle", .10), ("balanced", .20), ("compute", .40),
                     ("spike", .20), ("idle", .10)],
        "sawtooth": [("idle", .15), ("compute", .35), ("idle", .15), ("compute", .35)],
        "steady":   [("balanced", 1.0)],
        "burst":    [("idle", .30), ("spike", .10), ("idle", .30),
                     ("spike", .10), ("idle", .20)],
    }
    phases = SCENARIOS.get(scenario)
    if not phases:
        print(f"Unknown scenario '{scenario}'. Available: {list(SCENARIOS)}")
        sys.exit(1)

    print(f"[workload_generator] Scenario '{scenario}'  total={total_duration}s")
    for mode, frac in phases:
        phase_dur = total_duration * frac
        if phase_dur < 1:
            continue
        print(f"\n  ── phase: {mode}  ({phase_dur:.1f}s) ──")
        run_workload(mode, phase_dur, None)

    print("[workload_generator] Scenario complete.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="VM Workload Generator — aggressive resource stress tool"
    )
    ap.add_argument("--mode",      default="balanced",
                    choices=list(MODES),
                    help="Workload mode (default: balanced)")
    ap.add_argument("--scenario",  default=None,
                    choices=["ramp", "sawtooth", "steady", "burst"],
                    help="Multi-phase scenario — overrides --mode")
    ap.add_argument("--duration",  type=float, default=60.0,
                    help="Total duration in seconds (default: 60)")
    ap.add_argument("--intensity", type=float, default=None,
                    help="CPU intensity override 0.0-1.0 (uses mode default if omitted)")
    ap.add_argument("--list-modes", action="store_true",
                    help="Print available modes and exit")
    args = ap.parse_args()

    if args.list_modes:
        print(f"Detected {N_CORES} CPU core(s)\n")
        for name, cfg in MODES.items():
            print(f"  {name:10s}  {cfg['description']}")
        sys.exit(0)

    if args.scenario:
        run_scenario(args.scenario, args.duration)
    else:
        run_workload(args.mode, args.duration, args.intensity)


if __name__ == "__main__":
    main()
