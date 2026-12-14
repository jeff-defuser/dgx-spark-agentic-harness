"""Async SSH hardware telemetry sampler for DGX Spark nodes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class HostSnapshot:
    host: str
    hostname: str = ""
    kernel: str = ""
    driver: str = ""
    gpu_name: str = ""
    mem_total_gib: float = 0.0
    mem_avail_gib: float = 0.0
    swap_used_mib: float = 0.0
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    gpu_clock_mhz: float | None = None
    pstate: str = ""


async def _run_ssh(ssh_target: str, cmd: str, timeout: float = 10.0) -> str:
    proc = await asyncio.create_subprocess_exec(
        "ssh",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "BatchMode=yes",
        ssh_target,
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"ssh {ssh_target} failed ({proc.returncode}): {stderr.decode().strip()}")
    return stdout.decode().strip()


async def collect_host_info(ssh_target: str) -> dict[str, Any]:
    """Collect static + initial hardware/software parity info from a Spark node."""
    cmd = (
        "echo HOST=$(hostname); "
        "echo KERNEL=$(uname -r); "
        "echo OS=$(grep ^PRETTY_NAME= /etc/os-release | cut -d= -f2- | tr -d '\"'); "
        "awk '/MemTotal:/{mt=$2} /MemAvailable:/{ma=$2} /SwapTotal:/{st=$2} /SwapFree:/{sf=$2} "
        "END{printf \"MEM_TOTAL_KIB=%s\\nMEM_AVAIL_KIB=%s\\nSWAP_TOTAL_KIB=%s\\nSWAP_USED_KIB=%s\\n\", mt, ma, st, (st-sf)}' /proc/meminfo; "
        "nvidia-smi --query-gpu=name,driver_version,pstate,temperature.gpu,power.draw,clocks.current.graphics "
        "--format=csv,noheader,nounits | head -n 1 | awk -F', ' '{printf \"GPU_NAME=%s\\nDRIVER=%s\\nPSTATE=%s\\nTEMP=%s\\nPOWER=%s\\nCLOCK=%s\\n\", $1,$2,$3,$4,$5,$6}'; "
        "docker ps --format '{{.Names}}|{{.Image}}|{{.Status}}' 2>/dev/null | tr '\\n' ';' | awk '{print \"DOCKER=\"$0}'"
    )
    out = await _run_ssh(ssh_target, cmd)
    info: dict[str, Any] = {"ssh_target": ssh_target}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip().lower()] = v.strip()
    for key in ("mem_total_kib", "mem_avail_kib"):
        if key in info:
            try:
                info[key.replace("_kib", "_gib")] = round(float(info[key]) / (1024 * 1024), 2)
            except ValueError:
                pass
    for key in ("swap_total_kib", "swap_used_kib"):
        if key in info:
            try:
                info[key.replace("_kib", "_mib")] = round(float(info[key]) / 1024.0, 2)
            except ValueError:
                pass
    return info


class TelemetrySampler:
    """Polls GPU temperature, power, clock, MemAvailable, and SwapUsed over SSH while a benchmark runs."""

    def __init__(
        self,
        ssh_target: str | None,
        interval_s: float = 2.0,
        baseline_swap_mib: float | None = None,
        mem_floor_gib: float = 15.0,
    ):
        self.ssh_target = ssh_target
        self.interval_s = interval_s
        self.baseline_swap_mib = baseline_swap_mib
        self.mem_floor_gib = mem_floor_gib
        self.samples: list[dict[str, Any]] = []
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def _poll_once(self) -> dict[str, Any] | None:
        assert self.ssh_target is not None
        cmd = (
            "nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.current.graphics,pstate "
            "--format=csv,noheader,nounits | head -n 1; "
            "awk '/MemAvailable:/{ma=$2} /SwapTotal:/{st=$2} /SwapFree:/{sf=$2} END{printf \"%s %s\\n\", ma, (st-sf)}' /proc/meminfo"
        )
        try:
            out = await _run_ssh(self.ssh_target, cmd, timeout=4.0)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if len(lines) < 2:
                return None
            parts = [p.strip() for p in lines[0].split(",")]
            mem_parts = lines[1].split()
            mem_avail_gib = round(float(mem_parts[0]) / (1024 * 1024), 2)
            swap_used_mib = round(float(mem_parts[1]) / 1024.0, 2) if len(mem_parts) >= 2 else 0.0
            return {
                "temp_c": float(parts[0]) if parts[0] not in ("", "[N/A]", "N/A") else None,
                "power_w": float(parts[1]) if parts[1] not in ("", "[N/A]", "N/A") else None,
                "clock_mhz": float(parts[2]) if parts[2] not in ("", "[N/A]", "N/A") else None,
                "pstate": parts[3] if len(parts) > 3 else "",
                "mem_avail_gib": mem_avail_gib,
                "swap_used_mib": swap_used_mib,
            }
        except Exception:
            return None

    async def _loop(self) -> None:
        while not self._stop.is_set():
            sample = await self._poll_once()
            if sample is not None:
                self.samples.append(sample)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        if self.ssh_target:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> dict[str, Any]:
        if self._task:
            self._stop.set()
            await self._task
        if not self.samples:
            return {}
        temps = [s["temp_c"] for s in self.samples if s.get("temp_c") is not None]
        powers = [s["power_w"] for s in self.samples if s.get("power_w") is not None]
        clocks = [s["clock_mhz"] for s in self.samples if s.get("clock_mhz") is not None]
        mems = [s["mem_avail_gib"] for s in self.samples if s.get("mem_avail_gib") is not None]
        swaps = [s["swap_used_mib"] for s in self.samples if s.get("swap_used_mib") is not None]

        mem_min = round(min(mems), 2) if mems else None
        swap_baseline = (
            round(self.baseline_swap_mib, 2)
            if self.baseline_swap_mib is not None
            else (round(swaps[0], 2) if swaps else None)
        )
        swap_max = round(max(swaps), 2) if swaps else None
        swap_growth = (
            round(swap_max - swap_baseline, 2)
            if (swap_max is not None and swap_baseline is not None)
            else None
        )

        warnings: list[str] = []
        mem_ok: bool | None = None
        if mem_min is not None:
            mem_ok = mem_min >= self.mem_floor_gib
            if not mem_ok:
                warnings.append(f"MemAvailable dropped to {mem_min:.2f} GiB (< {self.mem_floor_gib:.1f} GiB floor)")

        swap_ok: bool | None = None
        if swap_growth is not None:
            swap_ok = swap_growth <= 0.0
            if not swap_ok:
                warnings.append(
                    f"Swap growth detected: +{swap_growth:.2f} MiB (baseline={swap_baseline:.2f}, max={swap_max:.2f})"
                )

        return {
            "sample_count": len(self.samples),
            "temp_c_avg": round(sum(temps) / len(temps), 1) if temps else None,
            "temp_c_max": round(max(temps), 1) if temps else None,
            "power_w_avg": round(sum(powers) / len(powers), 1) if powers else None,
            "power_w_max": round(max(powers), 1) if powers else None,
            "clock_mhz_avg": round(sum(clocks) / len(clocks), 0) if clocks else None,
            "clock_mhz_min": round(min(clocks), 0) if clocks else None,
            "mem_avail_gib_min": mem_min,
            "swap_used_mib_baseline": swap_baseline,
            "swap_used_mib_max": swap_max,
            "swap_growth_mib": swap_growth,
            "guardrail_mem_floor_ok": mem_ok,
            "guardrail_zero_swap_growth_ok": swap_ok,
            "guardrail_warnings": warnings,
        }
