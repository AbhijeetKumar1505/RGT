"""One-token WGPU check on Windows using Chrome's CPU Vulkan driver only."""

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]
MIB = 1024**2
LIMIT = 320 * MIB
TIMEOUT = 120
WEIGHTS = "b80c6676ad875bdf23d48b81b790d3c2145655387325ae8fc6369e07aca5b161"


class JobLimits(ct.Structure):
    """Windows JOBOBJECT_EXTENDED_LIMIT_INFORMATION, including basic limits."""

    _fields_ = [
        ("process_time", ct.c_int64), ("job_time", ct.c_int64),
        ("flags", ct.c_uint32), ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t),
        ("active", ct.c_uint32), ("affinity", ct.c_size_t),
        ("priority", ct.c_uint32), ("scheduling", ct.c_uint32),
        ("io_counters", ct.c_uint64 * 6),
        ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
        ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t),
    ]


def checked(result):
    if not result:
        raise ct.WinError(ct.get_last_error())
    return result


def headroom():
    memory = (ct.c_uint64 * 8)()  # MEMORYSTATUSEX, first two DWORDs packed
    memory[0] = ct.sizeof(memory)
    checked(ct.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ct.byref(memory)))
    return memory[2], memory[4]  # available physical memory and process commit


def limit_processes():
    # Join before spawning RGT. Children inherit the job at creation, so even
    # an allocation between samples is subject to the per-process commit cap.
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    ram, commit = headroom()
    if ram < max(4 * LIMIT, 1024 * MIB + LIMIT) or commit < 2048 * MIB:
        raise SystemExit(f"Insufficient memory ({ram//MIB} MiB available RAM, "
                         f"{commit//MIB} MiB remaining commit). No test started.")
    kernel.CreateJobObjectW.restype = ct.c_void_p
    job = ct.c_void_p(checked(kernel.CreateJobObjectW(None, None)))
    limits = JobLimits()
    limits.flags = 0x100 | 0x10  # JOB_OBJECT_LIMIT_PROCESS_MEMORY | AFFINITY
    limits.process_memory = LIMIT
    limits.affinity = 0b11  # at most two logical CPUs
    extended = 9  # JobObjectExtendedLimitInformation
    checked(kernel.SetInformationJobObject(job, extended, ct.byref(limits), ct.sizeof(limits)))
    checked(kernel.AssignProcessToJobObject(job, ct.c_void_p(-1)))

    def peak():
        checked(kernel.QueryInformationJobObject(
            job, extended, ct.byref(limits), ct.sizeof(limits), None
        ))
        return limits.peak_process / MIB

    return peak


def software_driver():
    chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application"
    manifests = list(chrome.glob("*/vk_swiftshader_icd.json"))
    if not manifests:
        raise SystemExit("No Chrome SwiftShader installation. No test started.")
    manifest = max(manifests, key=lambda path: path.stat().st_mtime)
    driver = manifest.parent / json.loads(manifest.read_text())["ICD"]["library_path"]
    if driver.resolve() != manifest.with_name("vk_swiftshader.dll") or not driver.is_file():
        raise SystemExit("Unexpected SwiftShader manifest. No test started.")
    return str(manifest)


def main():
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise SystemExit("Requires 64-bit Python on Windows.")
    if ct.windll.shell32.IsUserAnAdmin():
        raise SystemExit("Run without elevation so Vulkan honors driver selection.")
    exe = ROOT / "target/release/rgt-chatbot.exe"
    weights = ROOT / "checkpoints/chat-v1/model.mpk"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS:
        raise SystemExit("Expected the frozen chat-v1 checkpoint.")
    manifest = software_driver()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VK_", "CUBECL_"))}
    env.update(
        VK_DRIVER_FILES=manifest, VK_ICD_FILENAMES=manifest,
        VK_LOADER_LAYERS_DISABLE="~implicit~",
        CUBECL_WGPU_DEFAULT_DEVICE="Cpu", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    peak = limit_processes()
    start = monotonic()
    print(f"Process cap {LIMIT // MIB} MiB. Monitor baseline {peak():.1f} MiB.", flush=True)
    # An older executable rejects this flag before selecting a device.
    args = [exe, "chat", "--software-vulkan", "--checkpoint", "checkpoints/chat-v1",
            "--temp", "0", "--max-tokens", "1"]
    with subprocess.Popen(args, cwd=ROOT, env=env, text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
        done = Event()
        deadline = monotonic() + TIMEOUT

        def report():
            next_report = monotonic() + 10
            while not done.wait(0.25):
                if monotonic() >= deadline:
                    print(f"Stopping after {TIMEOUT} seconds.", flush=True)
                    child.kill()
                    return
                try:
                    ram, commit = headroom()
                except OSError:
                    child.kill()
                    raise
                if ram < 1024 * MIB or commit < 1536 * MIB:
                    print("Stopping for low system memory.", flush=True)
                    child.kill()
                    return
                if monotonic() >= next_report:
                    print(f"{monotonic()-start:.0f} s, peak {peak():.1f} MiB, "
                          f"free RAM {ram//MIB} MiB, commit left {commit//MIB} MiB", flush=True)
                    next_report += 10

        monitor = Thread(target=report, daemon=True)
        monitor.start()
        try:
            adapter = child.stdout.readline().strip()
            print(adapter, flush=True)
            if "SwiftShader" not in adapter or not adapter.endswith("(Cpu, Vulkan)"):
                if child.poll() is not None:
                    print(child.stdout.read())
                raise SystemExit("Software Vulkan adapter unconfirmed. No prompt sent.")
            while True:
                line = child.stdout.readline()
                if not line:
                    raise SystemExit("Checkpoint initialization failed.")
                if "RGT Interactive Chatbot" in line:
                    break
                if line.strip():
                    print(line.strip())
            print(f"Peak before prompt {peak():.1f} MiB.", flush=True)
            output, _ = child.communicate("who are you\nexit\n")
            print(output.strip())
            if child.returncode or "You > Bot > I'm" not in output.splitlines():
                raise SystemExit(f"First token check failed (exit {child.returncode}).")
        finally:
            done.set()
            monitor.join()
            if child.poll() is None:
                child.kill()
                child.wait()
            print(f"Peak process commit {peak():.1f} MiB. Elapsed {monotonic()-start:.2f} s.")


if __name__ == "__main__":
    main()
