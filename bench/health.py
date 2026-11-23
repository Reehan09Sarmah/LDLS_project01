import os
import threading
import time
from pathlib import Path

cpu = Path("/sys/devices/system/cpu")


def read(path, default=""):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def temp():
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        if read(zone / "type") == "x86_pkg_temp":
            return int(read(zone / "temp", "0")) / 1000.0
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):  # AMD: k10temp Tctl
        if read(hw / "name") == "k10temp":
            return int(read(hw / "temp1_input", "0")) / 1000.0
    return float("nan")


def charger():
    for ps in Path("/sys/class/power_supply").glob("*"):  # AC0 on the Intel laptop, ADP0 here
        if read(ps / "type") == "Mains":
            return read(ps / "online", "?")
    return "?"


def numbers(path, keys):
    out = {}
    for line in read(path).splitlines():
        parts = line.replace(":", " ").split()
        if parts and parts[0] in keys:
            out[parts[0]] = int(parts[1])
    return out


def throttle():
    total = 0
    for n in range(os.cpu_count()):
        for name in ("core_throttle_count", "package_throttle_count"):
            total += int(read(cpu / f"cpu{n}/thermal_throttle/{name}", "0") or 0)
    return total


def snapshot():
    mem = numbers("/proc/meminfo", {"MemAvailable", "SwapTotal", "SwapFree"})
    swap = numbers("/proc/vmstat", {"pswpin", "pswpout"})
    epp = sorted({read(cpu / f"cpu{n}/cpufreq/energy_performance_preference") for n in range(os.cpu_count())})
    return {
        "time": time.time(),
        "charger": charger(),
        "epp": ",".join(epp),
        "governor": read(cpu / "cpu0/cpufreq/scaling_governor"),
        "temp_c": temp(),
        "load1": float(read("/proc/loadavg", "0").split()[0]),
        "mem_avail_gib": mem.get("MemAvailable", 0) / 1048576,
        "swap_used_gib": (mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / 1048576,
        "pswpin": swap.get("pswpin", 0),
        "pswpout": swap.get("pswpout", 0),
        "throttle": throttle(),
    }


class sampler(threading.Thread):
    def __init__(self, cpus, period=0.5):
        super().__init__(daemon=True)
        self.cpus = cpus
        self.period = period
        self.temps = []
        self.freqs = []
        self.done = threading.Event()

    def run(self):
        while not self.done.is_set():
            self.temps.append(temp())
            values = [int(read(cpu / f"cpu{n}/cpufreq/scaling_cur_freq", "0")) / 1e6 for n in self.cpus]
            self.freqs.append(sum(values) / len(values))
            self.done.wait(self.period)

    def stop(self):
        self.done.set()
        self.join()
