"""Runs jobs in worker processes and watches the laptop: waits when it is hot, stops everything at the limit.

The CPU sensor is read through the ASUS driver with its "get status" call only. On other computers it is absent and
only the battery is watched.
"""
import ctypes
import struct
import sys
import threading
import time
import _thread
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

WARM, STOP, BATTERY = 75, 90, 25            # wait from WARM, stop everything at STOP (deg C); percent


class _Power(ctypes.Structure):
    _fields_ = [("plugged", ctypes.c_byte), ("flag", ctypes.c_byte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_byte),
                ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]


class Sensors:
    def __init__(self):
        self.handle = None
        if sys.platform == "win32":
            self.k = ctypes.WinDLL("kernel32")
            self.k.CreateFileW.restype = ctypes.c_void_p
            h = self.k.CreateFileW(r"\\.\ATKACPI", 0xC0000000, 3, None, 3, 0x80, None)
            self.handle = None if h in (None, ctypes.c_void_p(-1).value) else ctypes.c_void_p(h)

    def cpu(self):
        if self.handle is None:
            return None
        ask, out, n = struct.pack("<IIII", 0x53545344, 8, 0x00120094, 0), ctypes.create_string_buffer(16), ctypes.c_ulong()
        ok = self.k.DeviceIoControl(self.handle, 0x0022240C, ask, len(ask), out, 16, ctypes.byref(n), None)
        t = struct.unpack("<i", out.raw[:4])[0] - 65536 if ok else 0
        return t if 10 < t < 120 else None

    def battery(self):
        """Percent left when running on the battery, otherwise None."""
        p = _Power()
        if sys.platform != "win32" or not self.k.GetSystemPowerStatus(ctypes.byref(p)) or p.plugged == 1 or p.percent > 100:
            return None
        return p.percent


class Stopped(RuntimeError):
    pass


def cool():
    """Windows efficiency mode for the calling process: lower clock, much less heat. Other programs are not touched."""
    if sys.platform == "win32":
        k, state = ctypes.WinDLL("kernel32"), (ctypes.c_ulong * 3)(1, 1, 1)      # version, control and state: execution speed
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, state, ctypes.sizeof(state))
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)       # below normal


class watched:
    """`with watched(sensors):` reads the sensors four times a second in a thread and breaks off the work inside at the limit,
    also between two calls of check(). The work ends as soon as the running numpy or torch call returns."""

    def __init__(self, sensors, every=.25):
        self.sensors, self.every, self.reason, self.end, self.hottest = sensors, every, None, threading.Event(), 0

    def _look(self):
        while not self.end.wait(self.every):
            t = self.sensors.cpu()
            self.hottest = max(self.hottest, t or 0)
            if t is not None and t >= STOP:
                self.reason = f"CPU at {t} C (limit {STOP})"
                return _thread.interrupt_main()

    def __enter__(self):
        self.thread = threading.Thread(target=self._look, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, *_):
        self.end.set()
        if self.reason and kind in (None, KeyboardInterrupt):
            raise Stopped(self.reason) from None


def check(sensors):
    """For work inside this process: call it often; raises Stopped at the limit and waits a little when it is hot."""
    while True:
        t, b = sensors.cpu(), sensors.battery()
        if t is not None and t >= STOP:
            raise Stopped(f"CPU at {t} C (limit {STOP})")
        if b is not None and b <= BATTERY:
            raise Stopped(f"battery at {b} %")
        if t is None or t < WARM:
            return t
        time.sleep(1)


def run(work, jobs, workers=6, sensors=None, save=lambda tag, value: None):
    """Results {tag: value} of work(job) -> (tag, value). save() is called at once, so a stop loses only unfinished jobs."""
    cool()
    s = sensors or Sensors()
    has_sensor, todo, busy, out, hottest = s.cpu() is not None, list(jobs)[::-1], set(), {}, 0
    ex = ProcessPoolExecutor(workers, initializer=cool)
    try:
        while todo or busy:
            t, b = s.cpu(), s.battery()
            hottest = max(hottest, t or 0)
            if has_sensor and (t is None or t >= STOP):
                raise Stopped(f"CPU at {t} C (limit {STOP}): stopped, {len(out)} jobs done")
            if b is not None and b <= BATTERY:
                raise Stopped(f"battery at {b} %: stopped, {len(out)} jobs done")
            while todo and len(busy) < workers and (t or 0) < WARM:
                busy.add(ex.submit(work, todo.pop()))
            done, busy = wait(busy, timeout=.5, return_when=FIRST_COMPLETED) if busy else (time.sleep(.5) or set(), busy)
            for f in done:
                tag, value = f.result()
                out[tag] = value
                save(tag, value)
    except BaseException:
        for p in list((ex._processes or {}).values()):   # only our own workers
            p.terminate()
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()
    print(f"[guard] hottest CPU {hottest or 'unknown'} C, battery {s.battery() or 'plugged in'}", flush=True)
    return out
