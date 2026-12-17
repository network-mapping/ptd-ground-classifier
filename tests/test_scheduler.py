"""Checks of the scheduler (scheduler.py): the resource budget, the memory estimates and parallelism plans, planning a
batch, and running it (start order, limits, exclusive files, crash recovery). usage: python tests/test_scheduler.py

Three kinds of check:
  * GOLDEN_PLANS and GOLDEN_ESTIMATES are digests of what the first implementation (in pipeline.py, before the move)
    gave for 390 parallelism plans and 540 memory estimates;
  * tests/fixtures/scheduler_batch.json is everything pipeline.run_batch did under a fake executor in 14 scenarios, as
    the first implementation did it: the log, every submission, every in-process classification, the results;
  * the rest drive scheduler.run_files directly with a fake executor and a fake RAM reading."""
import contextlib
import hashlib
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import zlib
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import laspy
import numpy as np

from ground_classifier import halo, pipeline, processes, scheduler
from ground_classifier.las import LasDataset, LasFile
from ground_classifier.scheduler import BatchPlan, FileMemoryPlan, MemorySnapshot, ResourceBudget
from ground_classifier.utils.params import RunSettings

GB = 1024**3
MB = 1024**2
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "scheduler_batch.json"

GOLDEN_PLANS = ("91901eb7e95a", 390)
GOLDEN_ESTIMATES = ("03646774dc66", 540)

fails = 0
def ok(name, cond, note=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name + (" - " + note if note else ""), flush=True)
    fails += 0 if cond else 1


@contextlib.contextmanager
def patched(module, **attrs):
    saved = {name: getattr(module, name) for name in attrs}
    for name, value in attrs.items():
        setattr(module, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def digest(rows):
    return hashlib.sha1(repr(rows).encode()).hexdigest()[:12], len(rows)


def make_las(path, n, extent, seed=3):
    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = extent
    header = laspy.LasHeader(point_format=3, version="1.4")
    header.scales = (0.001, 0.001, 0.001)
    header.offsets = (xmin, ymin, 0.0)
    las = laspy.LasData(header)
    las.x = rng.uniform(xmin, xmax, n) if n else np.empty(0)
    las.y = rng.uniform(ymin, ymax, n) if n else np.empty(0)
    las.z = np.zeros(n)
    las.classification = np.full(n, 2, np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(path)
    return path


# ---- the swept inputs of the pure functions -------------------------------------------------------------------------

def sweep_plans():
    rows = []
    sizes = [(300 * MB, 280 * MB, w, l) for w in (1, 2, 4, 8, 16) for l in (0, 250 * MB)]
    sizes += [(2 * GB, 600 * MB, 6, 0), (6 * GB, GB, 8, GB // 2), (50 * MB, 10 * MB, 3, 0)]
    for (res, win, wins, likely), cpu, mem in itertools.product(sizes, (1, 2, 4, 8, 16, 64), (256 * MB, 700 * MB, 2 * GB, 8 * GB, 64 * GB)):
        plan = FileMemoryPlan(res, win, wins, likely)
        rows.append((res, win, wins, likely, cpu, mem, tuple(scheduler.plan_file_parallelism(plan, cpu, mem))))
    return rows


def sweep_estimates(tmp):
    rows = []
    cases = [(5000, (0, 0, 400, 300)), (1, (0, 0, 10, 10)), (0, (0, 0, 10, 10)), (30000, (0, 0, 2000, 1500)), (4000, (0, 0, 900, 120))]
    sources = {i: make_las(tmp / f"s{i}.las", n, ext, seed=i + 1) for i, (n, ext) in enumerate(cases)}
    neighbour = make_las(tmp / "nb.las", 6000, (400, 0, 800, 300), seed=9)
    for (i, (n, ext)), block, overlap, scale, halo_m, kind in itertools.product(
            enumerate(cases), (100.0, 250.0, 5000.0), (20.0, 80.0), (1.0, 1200 / 3937), (0.0, 10.0, 40.0), ("none", "plain", "density")):
        header = LasFile.from_file(sources[i]).header
        bounds = tuple(float(v) / scale for v in ext)
        caches, density = (), None
        if kind != "none":
            info = halo.create_halo_cache_worker(str(neighbour), ((-1e9, -1e9, 1e9, 1e9),), str(tmp / "c.bin"))
            caches = (info,) if kind == "density" else (halo.HaloCacheInfo(info.path, info.point_count, None),)
            density = halo.create_halo_cache_worker(str(sources[i]), (), str(tmp / "d.bin")).density
        plan = scheduler.estimate_target_memory(header, bounds, halo_m / scale, caches, scale, density, block, overlap)
        rows.append((i, block, overlap, round(scale, 6), halo_m, kind, (plan.resident, plan.window, plan.windows, plan.window_likely)))
    return rows


# ---- run_batch under a fake executor (the golden scenarios) ---------------------------------------------------------

def grid(count, size=400.0, n=3000, gap=1000.0):
    return [(f"t{i}", (i * gap, 0.0, i * gap + size, size), n) for i in range(count)]


SCENARIOS = {
    "single_file": dict(tiles=grid(1), cpu=4, mem=8 * GB, avail=12 * GB),
    "small_many": dict(tiles=grid(6), cpu=4, mem=4 * GB, avail=12 * GB),
    "mixed_sizes": dict(tiles=[("a", (0, 0, 2000, 300), 4000), ("b", (5000, 0, 5200, 200), 500), ("c", (9000, 0, 9900, 900), 20000),
                               ("d", (20000, 0, 20100, 100), 300), ("e", (30000, 0, 31500, 1500), 30000), ("f", (40000, 0, 40250, 250), 800)],
                        block=250.0, cpu=8, mem=int(1.5 * GB), avail=12 * GB),
    "ram_limited": dict(tiles=grid(5, n=8000), cpu=8, mem=700 * MB, avail=12 * GB),
    "ram_limited_typical": dict(tiles=grid(8, size=300.0, n=2000), cpu=16, mem=int(1.5 * GB), avail=12 * GB),
    "one_cpu": dict(tiles=grid(4), cpu=1, mem=8 * GB, avail=12 * GB),
    "helpers_unusable": dict(tiles=grid(4), cpu=4, mem=8 * GB, avail=12 * GB, helpers=False),
    "live_ram_guard": dict(tiles=grid(6, n=6000), cpu=8, mem=8 * GB, avail=int(4.6 * GB)),
    "pool_breaks": dict(tiles=grid(6), cpu=4, mem=8 * GB, avail=12 * GB, break_at=2),
    "pool_breaks_late_failure": dict(tiles=grid(6), cpu=4, mem=8 * GB, avail=12 * GB, break_at=1, fail_in_process=["t4"]),
    "worker_failures": dict(tiles=grid(5), cpu=4, mem=8 * GB, avail=12 * GB, fail=["t1", "t3"]),
    "in_process_failure": dict(tiles=grid(3), cpu=1, mem=8 * GB, avail=12 * GB, fail_in_process=["t1"]),
    "no_auto_parallel": dict(tiles=grid(4), cpu=4, mem=8 * GB, avail=12 * GB, auto_parallel=False),
    "neighbours": dict(tiles=[("n0", (0, 0, 100, 100), 2000), ("n1", (105, 0, 205, 100), 3000), ("n2", (210, 0, 310, 100), 2500)],
                       cpu=3, mem=4 * GB, avail=12 * GB, halo=10.0),
}


SETTINGS_SEEN = []  # for each in-process classification of run_scenario: was it given the run's settings object?


def normalise(lines):
    """Files that finish together are reported in the order of a set of futures, which is arbitrary: sort each run."""
    out, run = [], []
    for line in lines + [""]:
        if line.startswith(("Finished ", "FAILED ")):
            run.append(line)
            continue
        out.extend(sorted(run))
        run = []
        out.append(line)
    return out[:-1]


def run_scenario(name, scn, root):
    base = root / name
    paths = []
    for stem, extent, count in scn["tiles"]:
        xmin, ymin, xmax, ymax = extent
        path = base / f"{stem}.las"
        header = laspy.LasHeader(point_format=3, version="1.4")
        header.scales = (0.001, 0.001, 0.001)
        header.offsets = (xmin, ymin, 0.0)
        las = laspy.LasData(header)
        rng = np.random.default_rng(zlib.crc32(path.name.encode()))
        las.x, las.y, las.z = rng.uniform(xmin, xmax, count), rng.uniform(ymin, ymax, count), np.zeros(count)
        las.classification = np.full(count, 2, np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        las.write(path)
        paths.append(path)
    dataset = LasDataset(paths, units="metres")
    out = base / "out"
    tasks = [(p, out / f"{p.stem}_AdaptiveGround.laz") for p in paths]
    settings = RunSettings(block_size=scn.get("block", 5000.0), neighbour_halo_m=scn.get("halo", 0.0))
    events = {"submit": [], "here": [], "executors": []}

    class FakeResult:
        def __init__(self, stem):
            self.elapsed = 60.0 * (1 + len(stem))
            self.point_count = 1000
            self.class_counts = {2: 1}

    def describe(caches, tb, nb):
        return {"caches": [(c.path.name, c.point_count, c.density is None) for c in caches],
                "target": [round(v, 6) for v in tb], "neighbour": [round(v, 6) for v in nb]}

    def worker(input_text, output_text, caches, target_bounds, neighbour_bounds, settings_, unit_scale, window_workers=1, window_memory_budget=None):
        stem = Path(input_text).stem
        events["submit"].append({"file": stem, "out": Path(output_text).name, **describe(caches, target_bounds, neighbour_bounds), "scale": unit_scale,
                                 "same_settings": settings_ is settings, "threads": window_workers, "wmem": window_memory_budget})
        if stem in scn.get("fail", ()):
            raise RuntimeError(f"boom {stem}")
        return FakeResult(stem)

    def classify(source, output_path, settings_, window_workers=1, memory_budget=None, neighbour_caches=(), target_bounds=None, neighbour_bounds=None, input_unit_scale=None):
        stem = source.path.stem
        SETTINGS_SEEN.append(settings_ is settings)
        events["here"].append({"file": stem, **describe(neighbour_caches, target_bounds, neighbour_bounds), "scale": input_unit_scale,
                               "window_workers": window_workers, "memory_budget": memory_budget})
        if stem in scn.get("fail_in_process", ()):
            raise RuntimeError(f"in-process boom {stem}")
        return FakeResult(stem)

    class FakeExecutor:
        def __init__(self, max_workers=None):
            events["executors"].append(max_workers)
            self.count = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, *args):
            self.count += 1
            break_at = scn.get("break_at")
            if break_at is not None and self.count > break_at + 1:
                raise BrokenProcessPool("pool is broken")
            future = Future()
            if break_at is not None and self.count == break_at + 1:
                future.set_exception(BrokenProcessPool("a process in the pool was terminated abruptly"))
                return future
            try:
                future.set_result(fn(*args))
            except BaseException as exc:
                future.set_exception(exc)
            return future

    text = io.StringIO()
    if scn.get("helpers") is False:
        processes.disable_helpers()
    try:
        with patched(scheduler, memory_snapshot=lambda: MemorySnapshot(16 * GB, scn["avail"]), cpu_worker_budget=lambda requested=0: scn["cpu"],
                     safe_parallel_memory_budget=lambda limit=0.0: scn["mem"], ProcessPoolExecutor=FakeExecutor, AUTO_PARALLEL=scn.get("auto_parallel", True)), \
                patched(pipeline, classify_file_worker=worker, classify_file=classify), patched(os, cpu_count=lambda: 8), contextlib.redirect_stdout(text):
            results, failures, resources = pipeline.run_batch(tasks, dataset, settings, 0, 0.0)
    finally:
        processes.enable_helpers()
    log = text.getvalue()
    for p in paths:
        log = log.replace(str(p.parent), "<dir>")
    return {
        "log": normalise(log.splitlines()),
        "submitted": events["submit"],
        "in_process": events["here"],
        "executors": events["executors"],
        "results": sorted((p.stem, r.elapsed) for p, r in results.items()),
        "failures": sorted((p.stem, f"{type(e).__name__}: {e}") for p, e in failures),
        "resources": resources,
    }


# ---- driving run_files directly -------------------------------------------------------------------------------------

class FakeProcess:
    def __init__(self, exitcode):
        self.exitcode = exitcode

    def join(self, timeout=None):
        pass


class InstantExecutor:
    """Every job runs as it is submitted. `break_at`: the job with this index (from 0) fails with a broken pool and every
    later submission raises it. `processes`: what the pool reports of its helper processes."""

    def __init__(self, max_workers, break_at=None, processes=None, created=None):
        self.max_workers, self.break_at, self.count = max_workers, break_at, 0
        self._processes = dict(enumerate(processes or []))
        if created is not None:
            created.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        index, self.count = self.count, self.count + 1
        if self.break_at is not None and index > self.break_at:
            raise BrokenProcessPool("pool is broken")
        future = Future()
        if self.break_at is not None and index == self.break_at:
            future.set_exception(BrokenProcessPool("a process in the pool was terminated abruptly"))
            return future
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)
        return future


class Result:
    def __init__(self, name):
        self.name, self.elapsed = name, 120.0


def batch(sizes, run_plans, file_workers):
    """tasks and a plan from {name: (resident, window)} and {name: (files, threads, exclusive)}."""
    tasks = [(Path(f"/in/{name}.las"), Path(f"/out/{name}.laz")) for name in sizes]
    memory = {Path(f"/in/{name}.las"): FileMemoryPlan(res, win, 1, win) for name, (res, win) in sizes.items()}
    runs = {Path(f"/in/{name}.las"): plan for name, plan in run_plans.items()}
    return tasks, BatchPlan(memory, runs, file_workers)


def drive(tasks, plan, budget, break_at=None, processes=None, fail=(), fail_here=(), available=64 * GB, factory_args=None, helpers=True):
    """Run run_files with fakes. Returns (events, run, created executors): events are, in order, ("submit", name,
    threads, window memory), ("here", name, window threads, memory) and ("log", text)."""
    events, created = [], []

    def worker(name, threads, wmem):
        if name in fail:
            raise RuntimeError(f"boom {name}")
        return Result(name)

    def submit(executor, input_path, output_path, threads, wmem):
        events.append(("submit", input_path.stem, threads, wmem))
        return executor.submit(worker, input_path.stem, threads, wmem)

    def run_here(input_path, output_path, window_workers, memory):
        events.append(("here", input_path.stem, window_workers, memory))
        if input_path.stem in fail_here:
            raise RuntimeError(f"here boom {input_path.stem}")
        return Result(input_path.stem)

    factory = lambda max_workers: InstantExecutor(max_workers, break_at, processes, created)
    if not helpers:
        processes_module.disable_helpers()
    try:
        with patched(scheduler, log=lambda text: events.append(("log", text))):
            run = scheduler.run_files(tasks, plan, budget, submit=submit, run_here=run_here, executor_factory=factory,
                                      snapshot=lambda: MemorySnapshot(128 * GB, available))
    finally:
        processes_module.enable_helpers()
    return events, run, created


processes_module = processes


def waves(events):
    """The submissions between completions: [[names], ...]"""
    out, current = [], []
    for kind, *rest in events:
        if kind == "submit":
            current.append(rest[0])
        elif kind == "log" and rest[0].startswith(("Finished", "FAILED")) and current:
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def submitted(events):
    return [e[1] for e in events if e[0] == "submit"]


def logs(events):
    return [e[1] for e in events if e[0] == "log"]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="sched_"))
    try:
        # the pure functions, against what the first implementation gave
        got = digest(sweep_plans())
        ok("plan_file_parallelism: 390 combinations of file size, CPU and RAM give what the first implementation chose", got == GOLDEN_PLANS, str(got))
        got = digest(sweep_estimates(tmp))
        ok("estimate_target_memory: 540 combinations of tile, window layout, unit, halo and caches give what the first implementation estimated",
           got == GOLDEN_ESTIMATES, str(got))

        # plan_file_parallelism properties
        sane = True
        for res, win, wins, likely, cpu, mem, (files, threads, exclusive) in sweep_plans():
            sane &= 1 <= threads <= max(1, min(wins, cpu, scheduler.MAX_PARALLEL_WINDOWS)) and 1 <= files <= scheduler.MAX_PARALLEL_FILES
            if not exclusive:
                sane &= files * threads <= cpu and files * (res + threads * win) <= mem
            else:
                sane &= files == 1
        ok("plan_file_parallelism: shared plans fit the CPU and RAM budgets, exclusive ones are one file, threads never exceed the windows", sane)
        small = scheduler.plan_file_parallelism(FileMemoryPlan(50 * MB, 10 * MB, 1, 0), 16, 64 * GB)
        ok("plan_file_parallelism: small single-window files share the machine, as many at once as CPUs", small == (16, 1, False), str(small))
        huge = scheduler.plan_file_parallelism(FileMemoryPlan(6 * GB, GB, 8, GB // 2), 16, 4 * GB)
        ok("plan_file_parallelism: a file too big to share runs alone with all its windows", huge == (1, 8, True), str(huge))

        # estimates
        header = LasFile.from_file(make_las(tmp / "e.las", 5000, (0, 0, 400, 300))).header
        empty = LasFile.from_file(make_las(tmp / "empty.las", 0, (0, 0, 10, 10))).header
        none = scheduler.estimate_target_memory(header, (0, 0, 400, 300), 10.0, (), 1.0, None, 5000.0, 80.0)
        ok("estimate: no neighbours: 384 MB for the file plus its points, one window of 256 MB plus the points",
           none.windows == 1 and none.resident == int(384 * MB) + 5000 * max(96, header.point_format_size + 64)
           and none.window == scheduler.estimate_window_memory(5000), str(none))
        ok("estimate: an empty file has one window and the cautious figures", scheduler.estimate_target_memory(empty, (0, 0, 10, 10), 10.0, (), 1.0, None, 5000.0, 80.0).windows == 1)
        cut = scheduler.estimate_target_memory(header, (0, 0, 400, 300), 10.0, (), 1.0, None, 100.0, 20.0)
        ok("estimate: a smaller block size means more windows, each no larger", cut.windows == 12 and cut.window <= none.window, str(cut))
        cache = halo.HaloCacheInfo(tmp / "nb.bin", 50_000, None)
        with_cache = scheduler.estimate_target_memory(header, (0, 0, 400, 300), 10.0, (cache,), 1.0, None, 5000.0, 80.0)
        ok("estimate: a neighbour cache without a density grid counts in full, at 25 bytes a point", with_cache.resident <= none.resident + 50_000 * 25 and with_cache.resident > none.resident
           and with_cache.window > none.window, str(with_cache))
        class BadHeader:
            point_count, point_format_size = 100, 34
            extent_xy = (0.0, 0.0, float("nan"), float("nan"))
        ok("estimate: a header whose extent cannot be used falls back to one window of the cautious size",
           scheduler.estimate_target_memory(BadHeader(), (0, 0, 1, 1), 10.0, (), 1.0, None, 5000.0, 80.0).windows >= 1)

        # budgets
        with patched(scheduler, memory_snapshot=lambda: MemorySnapshot(32 * GB, 20 * GB)):
            auto = scheduler.safe_parallel_memory_budget()
            asked = scheduler.safe_parallel_memory_budget(10.0)
            greedy = scheduler.safe_parallel_memory_budget(100.0)
        ok("RAM budget: automatically the smaller of the free RAM above the 4 GB reserve and 55% of the total", auto == min(16 * GB, int(32 * GB * 0.55)), str(auto))
        ok("RAM budget: an explicit limit replaces the 55%, but never reaches into the reserve", asked == 10 * GB and greedy == 16 * GB, f"{asked} {greedy}")
        with patched(scheduler, memory_snapshot=lambda: MemorySnapshot(8 * GB, 3 * GB)):
            ok("RAM budget: never below 256 MB", scheduler.safe_parallel_memory_budget() == 256 * MB)
        with patched(os, cpu_count=lambda: 10):
            ok("CPU budget: 80% of the logical CPUs, or the request limited to them", (scheduler.cpu_worker_budget(), scheduler.cpu_worker_budget(4), scheduler.cpu_worker_budget(64)) == (8, 4, 10))
        with patched(os, cpu_count=lambda: None):
            ok("CPU budget: at least one", scheduler.cpu_worker_budget() == 1)
        lines = []
        with patched(scheduler, memory_snapshot=lambda: MemorySnapshot(32 * GB, 20 * GB), log=lines.append), patched(os, cpu_count=lambda: 10):
            budget = scheduler.resource_budget(4, 10.0)
        ok("resource_budget: the budget, and it is logged", budget == ResourceBudget(4, 10 * GB) and lines == ["Resource guard: 4/10 logical CPU slots; parallel RAM budget 10.0 GB; currently available 20.0 GB"], str(lines))

        # planning a batch
        names = ["a", "b", "c"]
        tasks = [(Path(f"/in/{n}.las"), Path(f"/out/{n}.laz")) for n in names]
        asked_for = []
        def estimate(path):
            asked_for.append(path.stem)
            return FileMemoryPlan(100 * MB, 50 * MB, 1, 50 * MB)
        plan = scheduler.plan_batch(tasks, estimate, ResourceBudget(8, 8 * GB))
        ok("plan_batch: each file is estimated once and planned; files at once is limited by files, CPUs and the best plan",
           asked_for == names and set(plan.run_plans) == set(plan.memory_plans) == {t[0] for t in tasks} and plan.file_workers == 3, str(plan.file_workers))
        asked_for.clear()
        for label, call in (("a single file", lambda: scheduler.plan_batch(tasks[:1], estimate, ResourceBudget(8, 8 * GB))),
                            ("one CPU slot", lambda: scheduler.plan_batch(tasks, estimate, ResourceBudget(1, 8 * GB)))):
            p = call()
            ok(f"plan_batch: {label}: nothing is estimated, the main process does the work", p == BatchPlan({}, {}, 1) and not asked_for)
        with patched(scheduler, AUTO_PARALLEL=False):
            ok("plan_batch: with automatic parallelism off: no plan", scheduler.plan_batch(tasks, estimate, ResourceBudget(8, 8 * GB)) == BatchPlan({}, {}, 1) and not asked_for)
        ok("plan_batch: a batch of nothing is a plan of nothing", scheduler.plan_batch([], estimate, ResourceBudget(8, 8 * GB)) == BatchPlan({}, {}, 1))
        ok("file_footprint and run_cost: resident plus a window; a whole machine's RAM for an exclusive file",
           scheduler.file_footprint(FileMemoryPlan(3, 4, 1)) == 7 and scheduler.run_cost((2, 3, False), FileMemoryPlan(10, 4, 5), ResourceBudget(8, 100)) == 22
           and scheduler.run_cost((1, 5, True), FileMemoryPlan(10, 4, 5), ResourceBudget(8, 100)) == 100)

        # run_files: start order and limits
        big = {"a": (GB, 500 * MB), "b": (3 * GB, GB), "c": (2 * GB, 700 * MB), "d": (GB, 500 * MB)}
        tasks, plan = batch(big, {n: (4, 1, False) for n in big}, 4)
        events, run, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB))
        ok("run_files: files start largest first, equal files in path order", submitted(events) == ["b", "c", "a", "d"], str(submitted(events)))
        ok("run_files: all four ran at once, and each is told its windows' RAM (threads x one window)", waves(events) == [["b", "c", "a", "d"]]
           and [(e[2], e[3]) for e in events if e[0] == "submit"] == [(1, GB), (1, 700 * MB), (1, 500 * MB), (1, 500 * MB)])
        ok("run_files: results are kept by input path, and the run reports how many files ran at once", set(run.results) == {t[0] for t in tasks} and run.files_at_once == 4 and not run.failures)
        ok("run_files: the end of the run says the most files running at once and the lowest free RAM", "Most files running at once: 4. Lowest free RAM seen during the run: 64.0 GB." in logs(events))

        five = {n: (GB, 500 * MB) for n in "abcde"}
        tasks, plan = batch(five, {n: (2, 1, False) for n in five}, 2)
        events, run, created = drive(tasks, plan, ResourceBudget(8, 100 * GB))
        ok("run_files: no more files at once than the plan says (2)", max(len(w) for w in waves(events)) == 2 and len(submitted(events)) == 5 and created[0].max_workers == 2)
        tasks, plan = batch(five, {n: (4, 3, False) for n in five}, 4)
        events, _, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB))
        ok("run_files: the CPU budget limits the window threads in flight (3 + 3 fit in 8, a third does not)", max(len(w) for w in waves(events)) == 2)
        ok("run_files: a file with 3 window threads is given 3 windows' worth of RAM", {(e[2], e[3]) for e in events if e[0] == "submit"} == {(3, 1500 * MB)})
        tasks, plan = batch(five, {n: (4, 1, False) for n in five}, 4)
        events, _, _ = drive(tasks, plan, ResourceBudget(8, 4 * GB))
        ok("run_files: the RAM budget limits the files in flight (1.5 GB each, 4 GB budget: two)", max(len(w) for w in waves(events)) == 2 and len(waves(events)) == 3, str(waves(events)))

        mixed = {"y": (GB, 500 * MB), "z": (GB, 500 * MB), "e": (800 * MB, 300 * MB)}
        tasks, plan = batch(mixed, {"y": (4, 1, False), "z": (4, 1, False), "e": (1, 4, True)}, 3)
        events, _, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB))
        ok("run_files: an exclusive file waits for an empty machine and nothing starts beside it", waves(events) == [["y", "z"], ["e"]], str(waves(events)))
        ok("run_files: ... and is given the whole RAM budget for its windows", [e[3] for e in events if e[:2] == ("submit", "e")] == [100 * GB])
        lead = {"e": (3 * GB, GB), "y": (GB, 500 * MB), "z": (GB, 500 * MB)}
        tasks, plan = batch(lead, {"e": (1, 4, True), "y": (4, 1, False), "z": (4, 1, False)}, 3)
        events, _, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB))
        ok("run_files: a big exclusive file starts first, alone, and the others share the machine afterwards", waves(events) == [["e"], ["y", "z"]], str(waves(events)))

        tasks, plan = batch(five, {n: (4, 1, False) for n in five}, 4)
        events, _, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB), available=int(4.5 * GB))
        ok("run_files: the live RAM guard holds files back when the machine has less free RAM than planned (4 GB is always spare)",
           waves(events) == [["a"], ["b"], ["c"], ["d"], ["e"]] and "Lowest free RAM seen during the run: 4.5 GB." in " ".join(logs(events)), str(waves(events)))
        events, _, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB), available=0)
        ok("run_files: a RAM reading of 0 (unknown) is ignored", len(waves(events)[0]) == 4 and "Lowest free RAM" not in " ".join(logs(events)))

        # the plan is announced
        lines = logs(drive(*batch(five, {n: (2, 1, False) for n in five}, 2), ResourceBudget(8, 100 * GB))[0])
        ok("run_files: the plan is logged before the first file starts", lines[0].startswith("Parallel plan: 2 file(s) at once, up to 1 window(s) in parallel inside a file; estimated 1.5 GB to 1.5 GB per file"), lines[0][:120])
        tasks, plan = batch(mixed, {"y": (4, 1, False), "z": (4, 1, False), "e": (1, 4, True)}, 3)
        lines = logs(drive(tasks, plan, ResourceBudget(8, 100 * GB))[0])
        ok("run_files: exclusive files are counted in the log", any(l.startswith("  1 large file(s) will run one at a time") for l in lines))
        tasks, plan = batch(five, {n: (2, 1, False) for n in five}, 2)
        lines = logs(drive(tasks, plan, ResourceBudget(16, 100 * GB))[0])
        ok("run_files: when RAM is what limits the files, the log says how to raise it", any(l.startswith("  RAM is the limit") and "ram_limit_gb" in l for l in lines))

        # failures
        tasks, plan = batch(five, {n: (4, 1, False) for n in five}, 4)
        events, run, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB), fail=("b", "d"))
        ok("run_files: a file that raises in a helper is a failure, the others finish", sorted(p.stem for p, _ in run.failures) == ["b", "d"] and sorted(p.stem for p in run.results) == ["a", "c", "e"]
           and "FAILED b.las: boom b" in logs(events))
        events, run, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB), fail=("a",), helpers=False)
        ok("run_files: helpers cannot run: it says so and classifies in this process", events[0] == ("log", "Helper processes cannot run on this machine (see the DIAGNOSIS above); classifying files one at a time with multi-threaded windows instead.")
           and [e[0] for e in events[1:] if e[0] != "log"] == ["here"] * 5 and run.files_at_once == 1 and not run.failures)

        # a helper process dies
        events, run, created = drive(tasks, plan, ResourceBudget(8, 100 * GB), break_at=2, processes=[FakeProcess(-11), FakeProcess(0), FakeProcess(-15)])
        text = " ".join(logs(events))
        ok("crash: the files that finished before the pool broke keep their results", {p.stem for p in run.results} >= {"a", "b"} and len(run.results) == 5 and not run.failures)
        ok("crash: the others (the one that died, the one that could not be submitted, the ones not started) are finished here, in path order",
           [e[1] for e in events if e[0] == "here"] == ["c", "d", "e"], str([e[1] for e in events if e[0] == "here"]))
        ok("crash: the log says how many were left and why the helper died", "WARNING: a helper process died during classification; 3 file(s) were left unfinished. Helper exit code(s): killed by signal 11. Finishing them one at a time" in text, text[-300:])
        events, run, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB), break_at=0)
        ok("crash: the operating system gave no exit code: it says so", "The operating system reported no exit code. Finishing" in " ".join(logs(events)) and sorted(p.stem for p in run.results) == list("abcde"))
        events, run, _ = drive(tasks, plan, ResourceBudget(8, 100 * GB), break_at=1, fail_here=("d",))
        ok("crash: a file that fails when finished here is a failure, and the rest go on", [p.stem for p, _ in run.failures] == ["d"] and "FAILED d.las: here boom d" in logs(events) and len(run.results) == 4)
        graded = {n: ((10 + i) * 100 * MB, 500 * MB) for i, n in enumerate("abcde")}
        tasks_g, plan_g = batch(graded, {n: (4, 1, False) for n in graded}, 4)
        events, run, _ = drive(tasks_g, plan_g, ResourceBudget(8, 100 * GB), break_at=2)
        ok("crash: files are started largest first (e, d, c) but the unfinished ones are finished in path order (a, b, c)",
           submitted(events)[:3] == ["e", "d", "c"] and [e[1] for e in events if e[0] == "here"] == ["a", "b", "c"], f"{submitted(events)} {[e[1] for e in events if e[0] == 'here']}")

        # in this process
        tasks, plan = batch({"a": (GB, GB), "b": (GB, GB)}, {}, 1)
        events, run, created = drive(tasks, plan, ResourceBudget(3, 5 * GB))
        ok("in process: one at a time, in task order, with the CPU slots as window threads (at most 8) and the whole RAM budget",
           [e for e in events if e[0] == "here"] == [("here", "a", 3, 5 * GB), ("here", "b", 3, 5 * GB)] and not created and run.files_at_once == 1)
        events, _, _ = drive(tasks, plan, ResourceBudget(30, 5 * GB))
        ok("in process: window threads are capped at 8", [e[2] for e in events if e[0] == "here"] == [8, 8])
        with patched(scheduler, AUTO_PARALLEL=False):
            events, _, _ = drive(tasks, plan, ResourceBudget(30, 5 * GB))
        ok("in process: ... and one without automatic parallelism", [e[2] for e in events if e[0] == "here"] == [1, 1])
        events, run, _ = drive(tasks, plan, ResourceBudget(3, 5 * GB), fail_here=("a",))
        ok("in process: a file that raises is a failure and the next one still runs", [p.stem for p, _ in run.failures] == ["a"] and [p.stem for p in run.results] == ["b"] and "FAILED a.las: here boom a" in logs(events))
        def interrupt(*args):
            raise KeyboardInterrupt
        try:
            scheduler.run_files(tasks, plan, ResourceBudget(3, GB), submit=None, run_here=interrupt)
            stopped = False
        except KeyboardInterrupt:
            stopped = True
        ok("in process: Ctrl+C is not swallowed as a failure", stopped)
        ok("run_files: no tasks, no work", drive([], BatchPlan({}, {}, 1), ResourceBudget(3, GB))[1] == scheduler.BatchRun({}, [], 1))

        # run_batch as a whole, under a fake executor, against what the first implementation did
        golden = json.loads(FIXTURE.read_text())
        root = tmp / "batch"
        for name, scn in SCENARIOS.items():
            record = json.loads(json.dumps(run_scenario(name, scn, root), default=str))
            expected = golden[name]
            differing = [k for k in expected if record.get(k) != expected[k]]
            ok(f"run_batch [{name}]: the log, every submission, every in-process run and the results are as the first implementation's", not differing, str(differing))
        ok("run_batch: the golden file covers exactly these scenarios", set(golden) == set(SCENARIOS))
        ok("run_batch: every in-process classification was given the run's own settings object", len(SETTINGS_SEEN) >= 14 and all(SETTINGS_SEEN), str(len(SETTINGS_SEEN)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("all passed" if not fails else f"{fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
