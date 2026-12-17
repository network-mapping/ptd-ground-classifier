"""Scheduling: how many files and windows run at once, and running a batch of files within those limits.

Independent input files use processes; independent windows of one long file use shared-memory threads. The two levels are
never nested. Automatic limits deliberately leave CPU and RAM for Windows, TerraScan and other applications.

  1. `resource_budget` says how many CPU slots and how much RAM the run may use.
  2. `estimate_target_memory` prices a file from its header and its neighbour caches (nothing is read or allocated);
     `plan_file_parallelism` turns that into how many files of that size run at once and how many windows each runs in
     parallel; `plan_batch` does this for every file of the batch.
  3. `run_files` starts the files, largest first, while the running totals stay inside the budgets, and finishes in this
     process any file whose helper process died.

Everything here changes only WHEN each file and window is processed, never how, so no estimate can alter a result.
Nothing in this module knows how a file is classified: `run_files` is given a `submit` function (start a file on an
executor) and a `run_here` function (classify a file in this process), and the executor and the RAM reading can be
replaced too, so the order, the limits and the crash recovery can be driven by a test.
"""
from __future__ import annotations

import math
import os
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .halo import (
    DENSITY_ESTIMATE_MARGIN,
    HALO_CACHE_BYTES_PER_POINT,
    HaloCacheInfo,
    SourceDensity,
    density_points_in_rect,
    expand_bounds,
)
from .las import LasHeader
from .processes import dead_helper_exit_codes, helpers_usable, pool_processes
from .utils.helpers import format_memory
from .utils.loggers import log
from .windows import estimate_window_memory, window_cores_for_extent

AUTO_PARALLEL = True
# Automatic mode may use up to 80% of logical CPUs, leaving the remainder for
# Windows, decompression, storage and interactive work. Six files is a ceiling,
# not a forced count: the scheduler still reduces concurrency for CPU and RAM.
CPU_BUDGET_FRACTION = 0.80
# Ceiling on concurrent file processes. The real number is whatever fits the
# CPU budget and the RAM budget (see plan_file_parallelism); this is only a
# hard stop below the Windows limit of 61 workers per process pool.
MAX_PARALLEL_FILES = 60
# Raised from a hard 4, but deliberately matched to windows.TURBO_MAX_INTERNAL_WINDOWS
# (8) rather than pushed to the full CPU budget - see the overlap-ratio
# note in windows.py. window_workers is still clamped to the real window count for
# this tile, so smaller/sparser tiles are unaffected.
MAX_PARALLEL_WINDOWS = 8
RAM_BUDGET_FRACTION = 0.55
MIN_FREE_RAM_GB = 4.0

# Conservative peak-memory estimates used only to decide concurrency. They do
# not allocate memory and do not alter classification. If a block is larger
# than the safe budget it still runs, but by itself. (The per-window figures
# are in windows.py.)
FILE_FIXED_MEMORY_MB = 384.0
FULL_FILE_BYTES_PER_POINT = 96

# Scheduling only: how much work N windows of one file get done when they
# run on parallel threads of one process, relative to one window alone
# (N ** 0.95: four windows count as about 3.7). Separate files in separate
# processes count in full. Two windows on two threads measured at very
# nearly twice the speed of one after the other (the heavy steps release
# Python's interpreter lock), hence a value close to 1. Used solely to
# choose between "more files at once" and "more windows at once" - it has
# no effect on any result.
WINDOW_THREAD_SCALING = 0.95

Bounds = tuple[float, float, float, float]
Task = tuple[Path, Path]  # (input, output)


@dataclass(frozen=True)
class MemorySnapshot:
    """Physical and currently available memory, in bytes."""

    total: int
    available: int


@dataclass(frozen=True)
class ResourceBudget:
    """What the run may use: CPU slots, and bytes of RAM for concurrently active jobs."""

    cpu_slots: int
    memory_bytes: int


@dataclass(frozen=True)
class FileMemoryPlan:
    """Scheduling estimate for one target file (bytes; never allocated).

    resident: the file itself plus its neighbour context, held for as long
        as the file is being processed.
    window:   working memory of its largest processing window, as an upper
        bound (used wherever files have to fit beside each other).
    windows:  how many processing windows it will be split into.
    window_likely: the same window without the safety margin - the best
        guess, used only to predict how many windows a file run by itself
        will manage at once (that run is governed by exact window sizes
        once the file is loaded, not by this figure).
    """

    resident: int
    window: int
    windows: int
    window_likely: int = 0


@dataclass(frozen=True)
class BatchPlan:
    """How the batch will be run: every file's estimate and plan, and how many files may run at once.

    run_plans: per file, (files at once, windows in parallel inside it, exclusive), see plan_file_parallelism.
    file_workers: 1 means the main process does the work itself; more means helper processes. Both dicts are empty
        when the batch is not planned (a single file, one CPU slot, or automatic parallelism off).
    """

    memory_plans: dict[Path, FileMemoryPlan]
    run_plans: dict[Path, tuple[int, int, bool]]
    file_workers: int


@dataclass(frozen=True)
class BatchRun:
    """What `run_files` did: each finished file's result, the files that failed, and how many files ran at once."""

    results: dict[Path, Any]
    failures: list[tuple[Path, BaseException]]
    files_at_once: int


def memory_snapshot() -> MemorySnapshot:
    """Return total/available RAM without adding a psutil dependency."""
    if sys.platform == "win32":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("available_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.length = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(status)
            ):
                return MemorySnapshot(
                    int(status.total_physical),
                    int(status.available_physical),
                )
        except (AttributeError, OSError, ValueError):
            pass

    try:
        values: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                name, value = line.split(":", 1)
                values[name] = int(value.split()[0]) * 1024
        total = values.get("MemTotal", 0)
        available = values.get(
            "MemAvailable",
            values.get("MemFree", 0),
        )
        if total and available:
            return MemorySnapshot(total, available)
    except (OSError, ValueError, IndexError):
        pass

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total = int(os.sysconf("SC_PHYS_PAGES")) * page_size
        available = int(os.sysconf("SC_AVPHYS_PAGES")) * page_size
        if total and available:
            return MemorySnapshot(total, available)
    except (AttributeError, OSError, ValueError):
        pass

    # A deliberately cautious fallback for uncommon platforms.
    fallback = 8 * 1024**3
    return MemorySnapshot(fallback, fallback // 2)


def safe_parallel_memory_budget(user_limit_gb: float = 0.0) -> int:
    """Return a guarded budget for concurrently active classification jobs."""
    snapshot = memory_snapshot()
    reserve = int(MIN_FREE_RAM_GB * 1024**3)
    after_reserve = max(0, snapshot.available - reserve)
    automatic = min(
        after_reserve,
        int(snapshot.total * RAM_BUDGET_FRACTION),
    )
    if user_limit_gb > 0:
        # An explicit request replaces the automatic share of total RAM, in
        # either direction, but can never reach into the free-memory
        # reserve: on a machine dedicated to this run, asking for more than
        # the automatic 55% lets more files run at once.
        requested = int(user_limit_gb * 1024**3)
        automatic = min(after_reserve, requested)
    return max(256 * 1024**2, automatic)


def cpu_worker_budget(requested_workers: int = 0) -> int:
    """Return a bounded total worker budget for this invocation."""
    logical = max(1, os.cpu_count() or 1)
    if requested_workers > 0:
        return max(1, min(int(requested_workers), logical))
    return max(1, int(math.floor(logical * CPU_BUDGET_FRACTION)))


def resource_budget(requested_workers: int, requested_ram_limit_gb: float) -> ResourceBudget:
    """The run's CPU and RAM budget (0 = automatic), logged."""
    cpu_budget = cpu_worker_budget(requested_workers)
    memory_budget = safe_parallel_memory_budget(requested_ram_limit_gb)
    logical_cpus = max(1, os.cpu_count() or 1)
    snapshot = memory_snapshot()
    log(
        f"Resource guard: {cpu_budget}/{logical_cpus} logical CPU slots; "
        f"parallel RAM budget {format_memory(memory_budget)}; "
        f"currently available {format_memory(snapshot.available)}"
    )
    return ResourceBudget(cpu_budget, memory_budget)


def estimate_target_memory(
    header: LasHeader,
    neighbour_bounds: Bounds,
    halo: float,
    neighbour_caches: tuple[HaloCacheInfo, ...],
    unit_scale: float,
    density: SourceDensity | None,
    block_size: float,
    block_overlap: float,
) -> FileMemoryPlan:
    """Memory estimate for one target file, for scheduling only.

    Same model as the original whole-file estimate (resident file + neighbour
    context + working memory per window), but split into its parts so the
    scheduler can price "this file with N windows running at once", and
    with the two quantities the older estimate had to guess replaced by
    measured upper bounds when the neighbour-cache pass has provided
    point-density grids:

      * each processing window's point count, from the file's real window
        layout, its own density grid and its neighbours' grids, instead of
        "the whole file plus every neighbouring cache in one window";
      * the neighbour context this file will load, from the neighbours'
        grids, instead of the full size of every neighbouring cache.

    Every measured figure is an over-count (whole grid cells, plus
    DENSITY_ESTIMATE_MARGIN). Falls back to the older, more cautious
    figures whenever a grid is missing or anything looks inconsistent.

    `header` is the target's LAS header (point count, record size, extent), `neighbour_bounds` its footprint and `halo`
    the neighbour halo, both in the file's unit; `block_size` and `block_overlap` (metres) are the run's window layout.
    """
    point_count = max(0, int(header.point_count))
    cache_points = sum(info.point_count for info in neighbour_caches)
    file_resident = int(
        FILE_FIXED_MEMORY_MB * 1024**2
        + point_count
        * max(FULL_FILE_BYTES_PER_POINT, header.point_format_size + 64)
    )
    cautious_resident = file_resident + int(
        cache_points * HALO_CACHE_BYTES_PER_POINT
    )
    cautious_window = estimate_window_memory(point_count + cache_points)
    window_count = 1
    if point_count <= 0:
        return FileMemoryPlan(
            cautious_resident, cautious_window, 1, cautious_window
        )
    try:
        bxmin, bymin, bxmax, bymax = header.extent_xy
        cores = [
            core
            for _, core in window_cores_for_extent(
                bxmin * unit_scale,
                bymin * unit_scale,
                bxmax * unit_scale,
                bymax * unit_scale,
                point_count,
                block_size,
            )
        ]
        window_count = max(1, len(cores))

        expanded = expand_bounds(neighbour_bounds, halo)

        def neighbour_points(
            rect: Bounds,
            margin: float = DENSITY_ESTIMATE_MARGIN,
        ) -> int:
            """Upper bound on loaded neighbour points inside ``rect``."""
            clipped = (
                max(rect[0], expanded[0]),
                max(rect[1], expanded[1]),
                min(rect[2], expanded[2]),
                min(rect[3], expanded[3]),
            )
            if clipped[0] > clipped[2] or clipped[1] > clipped[3]:
                return 0
            total = 0
            for info in neighbour_caches:
                if info.density is None:
                    total += info.point_count
                else:
                    total += min(
                        info.point_count,
                        density_points_in_rect(info.density, clipped),
                    )
            return min(cache_points, int(math.ceil(total * margin)))

        halo_points = neighbour_points(expanded)
        own_density = (
            density
            if density is not None and sum(density.counts) == point_count
            else None
        )
        overlap = block_overlap / max(unit_scale, 1.0e-9)
        largest_window = 0
        likely_window = 0
        for core in cores:
            rect = (
                core[0] / unit_scale - overlap,
                core[1] / unit_scale - overlap,
                core[2] / unit_scale + overlap,
                core[3] / unit_scale + overlap,
            )
            own_points = (
                point_count
                if own_density is None
                else min(
                    point_count,
                    int(
                        math.ceil(
                            density_points_in_rect(own_density, rect)
                            * DENSITY_ESTIMATE_MARGIN
                        )
                    ),
                )
            )
            largest_window = max(
                largest_window, own_points + neighbour_points(rect)
            )
            likely_window = max(
                likely_window,
                (
                    point_count
                    if own_density is None
                    else min(
                        point_count,
                        density_points_in_rect(own_density, rect),
                    )
                )
                + neighbour_points(rect, 1.0),
            )
        measured_resident = file_resident + int(
            halo_points * HALO_CACHE_BYTES_PER_POINT
        )
        measured_window = estimate_window_memory(largest_window)
        likely_window_memory = estimate_window_memory(likely_window)
    except Exception:
        return FileMemoryPlan(
            cautious_resident, cautious_window, window_count, cautious_window
        )
    return FileMemoryPlan(
        min(cautious_resident, measured_resident),
        min(cautious_window, measured_window),
        window_count,
        min(cautious_window, measured_window, likely_window_memory),
    )


def plan_file_parallelism(
    plan: FileMemoryPlan,
    cpu_budget: int,
    memory_budget: int,
) -> tuple[int, int, bool]:
    """Choose how a file of this size is run: (files at once, windows in
    parallel inside each, exclusive).

    Every mix of "F files at once, W windows at once in each" that fits the
    RAM budget (F * (resident + W * window)) and the CPU budget (F * W) is
    scored by the work it gets done at once, F * W ** WINDOW_THREAD_SCALING,
    and the best is taken; ties go to more files.

    One more option is always available and is what earlier builds did for
    large files: run the file by itself with its windows in parallel, the
    windows alone held to the RAM budget from their exact sizes once the
    file is loaded. That is returned as exclusive=True when it beats every
    shared mix, so a large file is never run in a slower arrangement than
    it was before.
    """
    most_windows = max(1, min(plan.windows, cpu_budget, MAX_PARALLEL_WINDOWS))

    def work_rate(threads: int) -> float:
        """Windows really in progress at once for a file given ``threads``.

        A file's windows are worked through in rounds, so three threads on
        a four-window file finish no sooner than two threads would."""
        rounds = int(math.ceil(max(plan.windows, 1) / threads))
        return (max(plan.windows, 1) / rounds) ** WINDOW_THREAD_SCALING

    best_rate = 0.0
    best_files = 0
    best_threads = 1
    for threads in range(1, most_windows + 1):
        files = min(
            cpu_budget // threads,
            memory_budget // max(plan.resident + threads * plan.window, 1),
            MAX_PARALLEL_FILES,
        )
        if files < 1:
            continue
        rate = files * work_rate(threads)
        if rate > best_rate + 1.0e-9 or (
            abs(rate - best_rate) <= 1.0e-9 and files > best_files
        ):
            best_rate, best_files, best_threads = rate, files, threads
    likely = plan.window_likely if plan.window_likely > 0 else plan.window
    alone_threads = max(
        1, min(most_windows, memory_budget // max(likely, 1))
    )
    if best_files < 1 or work_rate(alone_threads) > best_rate + 1.0e-9:
        return 1, most_windows, True
    return int(best_files), int(best_threads), False


def plan_batch(
    tasks: list[Task],
    estimate: Callable[[Path], FileMemoryPlan],
    budget: ResourceBudget,
) -> BatchPlan:
    """Plan how the batch is run.

    Every file gets its own memory estimate (`estimate(input_path)`) and its own plan: how many
    files of that size can run at once and how many of each file's
    windows run in parallel (plan_file_parallelism). Large files end
    up one at a time with all their windows in parallel, as earlier
    builds ran them; smaller files run several at once. Earlier builds sized the
    whole batch by its single largest file, so one large tile forced
    every small tile to be processed one at a time as well.
    """
    file_workers = 1
    memory_plans: dict[Path, FileMemoryPlan] = {}
    run_plans: dict[Path, tuple[int, int, bool]] = {}
    if AUTO_PARALLEL and len(tasks) > 1 and budget.cpu_slots > 1:
        for input_path, _ in tasks:
            memory_plans[input_path] = estimate(input_path)
            run_plans[input_path] = plan_file_parallelism(
                memory_plans[input_path], budget.cpu_slots, budget.memory_bytes
            )
        # Helper processes are only worth starting when at least one
        # file can share the machine with another. If every file has to
        # run by itself, the main process does the work directly, exactly as before.
        file_workers = min(
            len(tasks),
            MAX_PARALLEL_FILES,
            budget.cpu_slots,
            max(files for files, _, _ in run_plans.values()),
        )
    return BatchPlan(memory_plans, run_plans, file_workers)


# Starts one file on `executor` with this many window threads and window RAM budget; returns its future.
Submit = Callable[[Any, Path, Path, int, "int | None"], Future]
# Classifies one file in this process (input, output, window threads, RAM budget) and returns its result.
RunHere = Callable[[Path, Path, int, int], Any]


def run_files(
    tasks: list[Task],
    plan: BatchPlan,
    budget: ResourceBudget,
    *,
    submit: Submit,
    run_here: RunHere,
    executor_factory: Callable[..., Any] | None = None,
    snapshot: Callable[[], MemorySnapshot] | None = None,
) -> BatchRun:
    """Run `tasks` as planned: in helper processes when `plan` allows several files at once, else in this process.

    A file that raises is recorded in the failures and the batch goes on. `executor_factory(max_workers=n)` makes the
    process pool (default ProcessPoolExecutor) and `snapshot()` reads free RAM (default memory_snapshot).
    """
    executor_factory = executor_factory or ProcessPoolExecutor
    snapshot = snapshot or memory_snapshot
    results: dict[Path, Any] = {}
    failures: list[tuple[Path, BaseException]] = []

    file_workers = plan.file_workers
    if file_workers > 1 and not helpers_usable():
        log(
            "Helper processes cannot run on this machine (see the "
            "DIAGNOSIS above); classifying files one at a time with "
            "multi-threaded windows instead."
        )
        file_workers = 1

    if file_workers > 1:
        _log_parallel_plan(tasks, plan, budget, file_workers)
        crashed = _run_in_pool(
            tasks, plan, budget, file_workers, submit, executor_factory, snapshot, results, failures
        )
        if crashed:
            crashed.sort(key=lambda task: str(task[0]))
            _run_in_process(crashed, budget, run_here, results, failures)
    else:
        _run_in_process(tasks, budget, run_here, results, failures)
    return BatchRun(results, failures, file_workers)


def file_footprint(plan: FileMemoryPlan) -> int:
    """Size measure used only to order files, largest first."""
    return plan.resident + plan.window


def run_cost(
    run_plan: tuple[int, int, bool], plan: FileMemoryPlan, budget: ResourceBudget
) -> int:
    """Estimated memory a file occupies while it runs."""
    _, threads, exclusive = run_plan
    if exclusive:
        return budget.memory_bytes
    return plan.resident + threads * plan.window


def _log_parallel_plan(
    tasks: list[Task], plan: BatchPlan, budget: ResourceBudget, most: int
) -> None:
    memory_plans, run_plans = plan.memory_plans, plan.run_plans
    memory_budget, cpu_budget = budget.memory_bytes, budget.cpu_slots

    def footprint(input_path: Path) -> int:
        return file_footprint(memory_plans[input_path])

    sizes = sorted(footprint(input_path) for input_path, _ in tasks)
    exclusive_count = sum(
        1 for _, _, exclusive in run_plans.values() if exclusive
    )
    fewest_files = min(files for files, _, _ in run_plans.values())
    most_windows = max(threads for _, threads, _ in run_plans.values())
    log(
        f"Parallel plan: {fewest_files}"
        + (f" to {most}" if most != fewest_files else "")
        + " file(s) at once, up to "
        f"{most_windows} window(s) in parallel inside a file; "
        f"estimated {format_memory(sizes[0])} to "
        f"{format_memory(sizes[-1])} per file (one window) against "
        f"a {format_memory(memory_budget)} RAM budget and "
        f"{cpu_budget} CPU slots."
    )
    if exclusive_count:
        log(
            f"  {exclusive_count:,} large file(s) will run one at a "
            "time with their windows in parallel; the rest share "
            "the machine."
        )
    typical_files, typical_threads, _ = run_plans[
        sorted(run_plans, key=footprint)[len(run_plans) // 2]
    ]
    if typical_files * typical_threads < min(cpu_budget, len(tasks)):
        log(
            "  RAM is the limit: more would run at once with a "
            "larger RAM budget. If this machine is dedicated to "
            "the run, ram_limit_gb in the performance section of the config file "
            "raises it (4 GB of free RAM is always kept spare)."
        )


def _run_in_process(
    task_list: list[Task],
    budget: ResourceBudget,
    run_here: RunHere,
    results: dict[Path, Any],
    failures: list[tuple[Path, BaseException]],
) -> None:
    """Classify files one at a time in this process, with multi-threaded windows. A file that raises is recorded in
    ``failures`` and the batch continues."""
    window_workers = (
        min(MAX_PARALLEL_WINDOWS, budget.cpu_slots)
        if AUTO_PARALLEL
        else 1
    )
    for input_path, output_path in task_list:
        try:
            results[input_path] = run_here(
                input_path, output_path, window_workers, budget.memory_bytes
            )
        except Exception as exc:
            failures.append((input_path, exc))
            log(f"FAILED {input_path.name}: {exc}")


def _run_in_pool(
    tasks: list[Task],
    plan: BatchPlan,
    budget: ResourceBudget,
    most: int,
    submit: Submit,
    executor_factory: Callable[..., Any],
    snapshot: Callable[[], MemorySnapshot],
    results: dict[Path, Any],
    failures: list[tuple[Path, BaseException]],
) -> list[Task]:
    """Run the files on a process pool, up to `most` at once. Returns the files left unfinished because a helper
    process died outright (one dead helper breaks the pool for every unfinished file), to be finished by the caller in
    the main process rather than all reported FAILED."""
    memory_plans, run_plans = plan.memory_plans, plan.run_plans
    memory_budget, cpu_budget = budget.memory_bytes, budget.cpu_slots
    crashed_tasks: list[Task] = []
    crashed_processes: list = []

    # Largest first. Every file still waiting is then no larger than
    # any file already running, so whenever one finishes the next in
    # line fits: no file can be starved and the number running rises
    # naturally as the files get smaller.
    waiting = sorted(
        tasks,
        key=lambda task: (-file_footprint(memory_plans[task[0]]), str(task[0])),
    )
    next_position = 0
    in_flight: dict[object, tuple[Path, Path, int, int]] = {}
    in_flight_memory = 0
    in_flight_threads = 0
    exclusive_running = False
    most_in_flight = 0
    lowest_available: int | None = None
    pool_broken = False
    free_reserve = int(MIN_FREE_RAM_GB * 1024**3)
    # No more helper processes than can ever be busy at once: an
    # idle helper still holds the imported libraries in memory.
    with executor_factory(max_workers=most) as executor:
        while next_position < len(waiting) or in_flight:
            while (
                not pool_broken
                and next_position < len(waiting)
                and len(in_flight) < most
            ):
                input_path, output_path = waiting[next_position]
                _, threads, exclusive = run_plans[input_path]
                estimate = run_cost(run_plans[input_path], memory_plans[input_path], budget)
                # A file always starts when nothing else is running
                # (an oversized file still runs, by itself). Beside
                # other files it must fit the RAM and CPU budgets on
                # paper AND the machine must really have that much
                # RAM free right now, in case the estimates are low
                # or another program is using memory. A file
                # planned to run by itself waits for an empty
                # machine and nothing starts beside it.
                if in_flight:
                    if exclusive or exclusive_running:
                        break
                    if in_flight_memory + estimate > memory_budget:
                        break
                    if in_flight_threads + threads > cpu_budget:
                        break
                    available_now = snapshot().available
                    if (
                        available_now > 0
                        and available_now - free_reserve < estimate
                    ):
                        break
                file_plan = memory_plans[input_path]
                try:
                    future = submit(
                        executor,
                        input_path,
                        output_path,
                        threads,
                        (
                            memory_budget
                            if exclusive
                            else threads * file_plan.window
                        ),
                    )
                except BrokenProcessPool:
                    pool_broken = True
                    break
                next_position += 1
                in_flight[future] = (
                    input_path, output_path, estimate, threads
                )
                in_flight_memory += estimate
                in_flight_threads += threads
                exclusive_running = exclusive
                most_in_flight = max(most_in_flight, len(in_flight))

            if not in_flight:
                # Only reachable when the pool has broken and
                # nothing is left running.
                break
            # The timeout re-checks free RAM once a minute when the
            # next file is being held back by the live-memory guard.
            completed, _ = wait(
                tuple(in_flight),
                timeout=60.0,
                return_when=FIRST_COMPLETED,
            )
            available_now = snapshot().available
            if available_now > 0 and (
                lowest_available is None
                or available_now < lowest_available
            ):
                lowest_available = available_now
            for future in completed:
                input_path, output_path, estimate, threads = (
                    in_flight.pop(future)
                )
                in_flight_memory -= estimate
                in_flight_threads -= threads
                if not in_flight:
                    exclusive_running = False
                try:
                    result = future.result()
                    results[input_path] = result
                    log(
                        f"Finished {input_path.name} in "
                        f"{result.elapsed / 60.0:.1f} minutes."
                    )
                except BrokenProcessPool:
                    pool_broken = True
                    if not crashed_processes:
                        crashed_processes = pool_processes(executor)
                    crashed_tasks.append((input_path, output_path))
                except BaseException as exc:
                    failures.append((input_path, exc))
                    log(f"FAILED {input_path.name}: {exc}")
    # Files never started because the pool broke first.
    crashed_tasks.extend(waiting[next_position:])
    log(
        f"Most files running at once: {most_in_flight}."
        + (
            " Lowest free RAM seen during the run: "
            f"{format_memory(lowest_available)}."
            if lowest_available is not None
            else ""
        )
    )
    if crashed_tasks:
        codes = dead_helper_exit_codes(crashed_processes)
        log(
            f"WARNING: a helper process died during classification; "
            f"{len(crashed_tasks):,} file(s) were left unfinished. "
            + (
                f"Helper exit code(s): {', '.join(codes)}. "
                if codes
                else "The operating system reported no exit code. "
            )
            + "Finishing them one at a time in the main process "
            "(slower, identical results). If the run stops again, "
            "the last file named below is the one being processed."
        )
    return crashed_tasks
