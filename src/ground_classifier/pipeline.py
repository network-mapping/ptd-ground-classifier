"""Batch pipeline: reads LAS/LAZ tiles, classifies them with the compiled
progressive-TIN core (see fast_ground.py) and writes them back.

How a block of points gets its class codes (ground, the three vegetation
bands, noise) is in reclassify.py. The pieces this module wires together:
tiles.py and halo.py (the neighbouring tiles' context), windows.py and
window_runner.py (cutting a tile into windows and classifying them),
exports.py (TIN and DTM files) and scheduler.py (how many files and windows
run at once, and running the batch). This module reads each tile, runs it
(classify_file) and writes the result, and run_batch drives the whole batch.

Every threshold is in metres. Input X/Y/Z are converted to metres once, in
memory, in classify_file(), using the run's unit (see las.LasDataset.metres_per_unit); the
LAS coordinates on disk are never rewritten.
"""

from __future__ import annotations

import faulthandler
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# If a compiled library crashes the interpreter, print where it happened.
# Module-level so spawned helper processes get it too.
try:
    faulthandler.enable()
except Exception:  # no usable stderr; diagnostics only, never fatal
    pass

# Small batched solves gain nothing from a BLAS thread pool, and several files
# or windows run at once.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

try:
    import numpy as np
except ImportError as exc:
    missing = getattr(exc, "name", "a required package")
    raise SystemExit(
        f"Missing Python package: {missing}\n"
        "Install dependencies with: pip install -r requirements.txt"
    ) from exc

from . import __version__
from .exports import file_exports
from .halo import (
    HaloCacheInfo,
    caches_for_target,
    load_halo_points,
    plan_neighbours,
    prepare_halo_caches,
    without_density,
)
from .las import (
    UNIT_LABELS,
    US_FEET_TO_METRES,
    LasDataset,
    LasFile,
    drop_extra_dimensions,
    write_tile,
)
from .reclassify import (
    application_code,
    reset_input_class_mask,
)
from .scheduler import (
    FileMemoryPlan,
    estimate_target_memory,
    plan_batch,
    resource_budget,
    run_files,
    safe_parallel_memory_budget,
)
from .tiles import footprint_function, halo_in_input_units
from .utils.loggers import _LOG_STATE, PERFORMANCE_STAGE_TIMINGS, log
from .utils.params import RunSettings
from .window_runner import SPARSE_FALLBACK_MAX_BUFFERED_POINTS, process_file_windows
from .windows import processing_windows

# Written into every output header so a file shows which version made it.
GENERATING_SOFTWARE = f"ground-classifier {__version__}"

# The settings of the run (engine, HAG bands, feature codes, neighbour halo,
# TIN and DTM export, window size and overlap) live in this module global,
# set in every process by configure_run() because spawned helpers do not
# inherit it. The default is for a caller that never configures a run.
RUN_SETTINGS = RunSettings()


def configure_run(settings: RunSettings) -> None:
    """Apply a run's settings to this process. Must be called at the start of
    every worker process (Windows multiprocessing spawns fresh interpreters
    that do not inherit the parent's mutated globals) - mirrors the
    configure_runtime() pattern."""
    global RUN_SETTINGS
    RUN_SETTINGS = settings


OUTPUT_SUFFIX = "_AdaptiveGround"

@dataclass(frozen=True)
class FileResult:
    """What one classified file produced (for the run manifest)."""

    elapsed: float
    point_count: int
    class_counts: dict


def configure_runtime(prefix: str = "") -> None:
    """Set the process-local log-line prefix (a worker tags its lines with its file)."""
    _LOG_STATE.prefix = prefix


# Output-header policy. TerraScan and some upstream workflows may leave a
# temporary Extra Bytes dimension named "Distance" in the input. It is not
# required by this classifier and should not be propagated to delivery files.
# All other input Extra Bytes dimensions and VLRs are preserved.
STRIP_OUTPUT_EXTRA_DIMENSIONS = ("Distance",)


def classify_file(
    source: LasFile,
    output_path: Path,
    window_workers: int = 1,
    memory_budget: int | None = None,
    neighbour_caches: tuple[HaloCacheInfo, ...] = (),
    target_bounds: tuple[float, float, float, float] | None = None,
    neighbour_bounds: tuple[float, float, float, float] | None = None,
    input_unit_scale: float = US_FEET_TO_METRES,
) -> FileResult:
    started = time.perf_counter()
    input_path = source.path
    log(f"\nReading: {input_path}")
    read_started = time.perf_counter()
    tile = source.read()
    if PERFORMANCE_STAGE_TIMINGS:
        log(
            f"TIMING LAZ read: "
            f"{time.perf_counter() - read_started:.1f} s"
        )

    # Read this file's raw, native-unit coordinates (feet or metres,
    # whichever the file actually uses - see unit_scale below). These
    # arrays are NEVER written back to the LAS; only temporary
    # metre-normalized copies are used for classification. Variable names
    # below keep their historical "_usft" suffix for now (from before this
    # tool supported metric input) - the values themselves are genuinely
    # native-unit, not always feet.
    target_x_usft = np.asarray(tile.x, dtype=np.float64)
    target_y_usft = np.asarray(tile.y, dtype=np.float64)
    target_z_usft = np.asarray(tile.z, dtype=np.float64)
    target_classification = np.asarray(
        tile.classification, dtype=np.uint8
    )
    target_point_count = target_x_usft.size
    if target_point_count == 0:
        removed_extra = drop_extra_dimensions(tile, STRIP_OUTPUT_EXTRA_DIMENSIONS)
        if removed_extra:
            log(
                "Removed temporary output Extra Bytes dimension(s): "
                + ", ".join(removed_extra)
            )
        log("Empty input tile: writing output with classification/header policy applied.")
        write_tile(output_path, tile, generating_software=GENERATING_SOFTWARE)
        return FileResult(time.perf_counter() - started, 0, {})

    # target_bounds / neighbour_bounds stay in the file's native input unit
    # (feet or metres) because halo discovery and cache filtering happen
    # before algorithm normalization to metres.
    if target_bounds is None:
        target_bounds = (
            float(np.min(target_x_usft)),
            float(np.min(target_y_usft)),
            float(np.max(target_x_usft)),
            float(np.max(target_y_usft)),
        )
    if neighbour_bounds is None:
        neighbour_bounds = target_bounds

    # unit_scale is metres-per-input-unit: US_FEET_TO_METRES for a
    # feet project, 1.0 for a metres project (las.LasDataset.metres_per_unit).
    # Callers that already resolved this pass it in; falling back to feet here
    # only matters for direct calls from outside run_batch()'s resolution, kept only
    # for backward compatibility with any external script calling classify_file
    # directly.
    unit_scale = (
        input_unit_scale if input_unit_scale is not None
        else US_FEET_TO_METRES
    )
    halo = halo_in_input_units(RUN_SETTINGS.neighbour_halo_m, unit_scale)

    halo_x_usft, halo_y_usft, halo_z_usft, halo_classification = load_halo_points(
        neighbour_caches, neighbour_bounds, halo
    )
    if halo_x_usft.size:
        all_x_usft = np.concatenate((target_x_usft, halo_x_usft))
        all_y_usft = np.concatenate((target_y_usft, halo_y_usft))
        all_z_usft = np.concatenate((target_z_usft, halo_z_usft))
        classification_in = np.concatenate(
            (target_classification, halo_classification)
        )
        log(
            f"Neighbour context: {halo_x_usft.size:,} points from "
            f"{len(neighbour_caches)} adjacent file(s), "
            f"{halo:.3f} native-unit halo "
            f"({RUN_SETTINGS.neighbour_halo_m:g} m physical)"
        )
    else:
        all_x_usft = target_x_usft
        all_y_usft = target_y_usft
        all_z_usft = target_z_usft
        classification_in = target_classification

    # ---- CRITICAL UNIT NORMALIZATION ----
    # Uniformly scale X, Y and Z to metres in memory. The original LAS point
    # records/header remain untouched; only the output classification byte is
    # changed. This avoids a fragile manual conversion of hundreds of distance,
    # RMSE, curvature and regression-conditioning constants.
    x = all_x_usft * unit_scale
    y = all_y_usft * unit_scale
    z = all_z_usft * unit_scale
    target_x = x[:target_point_count]
    target_y = y[:target_point_count]

    # Native-unit floating-point XYZ copies are no longer required once halo
    # selection is complete. Releasing them keeps peak memory close to what
    # a metres-only project would use, regardless of the input file's unit.
    del all_x_usft, all_y_usft, all_z_usft
    del target_x_usft, target_y_usft, target_z_usft
    if halo_x_usft.size:
        del halo_x_usft, halo_y_usft, halo_z_usft

    classification_out = classification_in.copy()
    reset_global = reset_input_class_mask(classification_out, RUN_SETTINGS.feature_codes)
    classification_out[reset_global] = application_code(RUN_SETTINGS.feature_codes, "unclassified")
    hag_out = np.full(x.size, np.nan, dtype=np.float32)

    windows = list(processing_windows(target_x, target_y, RUN_SETTINGS.block_size))
    log(
        f"Target points: {target_point_count:,}; context points: "
        f"{x.size - target_point_count:,}; processing window(s): "
        f"{len(windows)}"
    )
    actual_window_workers = max(1, min(window_workers, len(windows)))
    if memory_budget is None:
        memory_budget = safe_parallel_memory_budget()
    else:
        # Recheck after LAS decompression and full-cloud arrays are resident.
        memory_budget = min(
            memory_budget,
            safe_parallel_memory_budget(),
        )
    tin_export, dtm_export = file_exports(
        RUN_SETTINGS, input_path.stem, unit_scale, [core for _, core in windows]
    )
    processing_started = time.perf_counter()
    process_file_windows(
        windows,
        x,
        y,
        z,
        classification_in,
        classification_out,
        hag_out,
        actual_window_workers,
        memory_budget,
        RUN_SETTINGS,
        (target_bounds[2] * unit_scale, target_bounds[3] * unit_scale),
        target_point_count <= SPARSE_FALLBACK_MAX_BUFFERED_POINTS,
        tin_export,
        dtm_export,
    )
    if PERFORMANCE_STAGE_TIMINGS:
        log(
            f"TIMING classification windows: "
            f"{time.perf_counter() - processing_started:.1f} s"
        )

    tile.classification = classification_out[:target_point_count]

    # Do not propagate TerraScan's temporary Distance Extra Byte into the
    # classified output. This changes only the point-record layout/header; XYZ,
    # standard LAS dimensions, classifications and all other Extra Bytes/VLRs
    # remain intact.
    removed_extra = drop_extra_dimensions(tile, STRIP_OUTPUT_EXTRA_DIMENSIONS)
    if removed_extra:
        log(
            "Removed temporary output Extra Bytes dimension(s): "
            + ", ".join(removed_extra)
        )

    log(f"Writing: {output_path}")
    write_started = time.perf_counter()
    write_tile(output_path, tile, generating_software=GENERATING_SOFTWARE)
    if PERFORMANCE_STAGE_TIMINGS:
        log(
            f"TIMING LAZ write: "
            f"{time.perf_counter() - write_started:.1f} s"
        )

    elapsed = time.perf_counter() - started
    counts = {
        int(code): int(
            np.count_nonzero(
                classification_out[:target_point_count] == code
            )
        )
        for code in RUN_SETTINGS.feature_codes.application_codes
    }
    log(
        "Class counts: "
        + ", ".join(f"{code}={count:,}" for code, count in counts.items())
    )
    log(f"Completed in {elapsed / 60.0:.1f} minutes")
    return FileResult(elapsed, int(target_point_count), counts)


def classify_file_worker(
    input_path_text: str,
    output_path_text: str,
    neighbour_caches: tuple[HaloCacheInfo, ...],
    target_bounds: tuple[float, float, float, float],
    neighbour_bounds: tuple[float, float, float, float],
    settings: RunSettings,
    unit_scale: float,
    window_workers: int = 1,
    window_memory_budget: int | None = None,
) -> FileResult:
    """Top-level process target; paths avoid transferring point arrays.

    window_workers > 1 runs this file's windows on parallel threads, held to
    window_memory_budget by classify_file's own window scheduler - the same
    mechanism a single file run in the main process has always used.
    """
    input_path = Path(input_path_text)
    configure_runtime(f"[{input_path.stem}] ")
    configure_run(settings)
    return classify_file(
        LasFile.from_file(input_path),
        Path(output_path_text),
        window_workers=max(1, int(window_workers)),
        memory_budget=window_memory_budget,
        neighbour_caches=neighbour_caches,
        target_bounds=target_bounds,
        neighbour_bounds=neighbour_bounds,
        input_unit_scale=unit_scale,
    )


def reusable_existing_output(source: LasFile, output_path: Path) -> bool:
    """Return true for a complete output of this version with the expected layout.

    Output intentionally omits configured temporary Extra Bytes such as
    ``Distance``, so byte-for-byte point-format size equality with the input is
    no longer a valid resume test. Output from another version is rebuilt.
    """
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return False
    if output_path.stat().st_mtime < source.path.stat().st_mtime:
        return False
    try:
        stripped = {name.casefold() for name in STRIP_OUTPUT_EXTRA_DIMENSIONS}
        source_header = source.header
        expected_extra = tuple(
            name
            for name in source_header.extra_dimension_names
            if name.casefold() not in stripped
        )
        expected_signature = (
            int(source_header.point_count),
            int(source_header.point_format_id),
            expected_extra,
        )
        output_header = LasFile.from_file(output_path).header
        if output_header.generating_software != GENERATING_SOFTWARE:
            return False
        output_signature = (
            int(output_header.point_count),
            int(output_header.point_format_id),
            output_header.extra_dimension_names,
        )
        return expected_signature == output_signature
    except Exception:
        return False


def announce_run(settings: RunSettings, dataset: LasDataset) -> None:
    """Log what the run will do: the unit, the class codes, the exports and the engine settings that differ from the
    defaults."""
    unit_summary = UNIT_LABELS[dataset.units]
    low_veg, medium_veg, high_veg = settings.hag_bands
    low_code, medium_code, high_code = (
        application_code(settings.feature_codes, name)
        for name in ("low_vegetation", "medium_vegetation", "high_vegetation")
    )
    log(
        f"Unit mode: this run's input is {unit_summary} (from CRS metadata, "
        "the config file or --units). Classification geometry is normalized "
        "to metres in memory; LAS XYZ is never rewritten. Output vegetation: "
        f"class {low_code} <={low_veg:g} m, class {medium_code} {low_veg:g}-{medium_veg:g} m, "
        f"class {high_code} >={medium_veg:g} m (see the hag section of the config file)."
    )
    log(
        "Classes: input "
        + ", ".join(str(code) for code in settings.feature_codes.mapped_input_feature_codes)
        + " re-labelled as "
        + ", ".join(f"{name} {application_code(settings.feature_codes, name)}" for name in settings.feature_codes.application_names)
        + " (see the feature_codes section of the config file)."
    )

    if settings.tin_export_dir is not None:
        log(
            f"TIN export: one PLY per window in {settings.tin_export_dir}"
            + (f", triangle edges <= {settings.tin_max_edge:g} m" if settings.tin_max_edge > 0 else "")
        )
    if settings.dtm_export_dir is not None:
        log(
            f"DTM export: one GeoTIFF per window in {settings.dtm_export_dir}, cell "
            + (
                f"{settings.dtm_cell:g} (input unit)" if settings.dtm_cell > 0
                else "1 m / 3 ft (default for the file's unit)"
            )
        )
    changed = settings.engine.changed()
    log(
        "Engine settings (metres): "
        + (
            ", ".join(f"{k}={v:g}" for k, v in changed.items())
            if changed else "all defaults"
        )
        + " (see the engine section of the config file)"
    )


def run_batch(
    tasks: list[tuple[Path, Path]],
    dataset: LasDataset,
    settings: RunSettings,
    requested_workers: int,
    requested_ram_limit_gb: float,
) -> tuple[dict[Path, FileResult], list[tuple[Path, BaseException]], dict]:
    """Classify ``tasks`` (input, output) with the resource-aware scheduler.

    ``dataset`` holds every file the run knows about: the tasks' inputs and
    the other tiles beside them (``LasDataset(..., siblings=True)``), whose
    points give a tile its neighbour context but are not written unless they
    are tasks too. Its units are the run's. Returns the per-file results, the
    files that failed, and the CPU/RAM limits the scheduler used.

    The steps are: announce the settings, take the resource budget, find the
    neighbours and build their caches (halo.py), plan the batch and run it
    (scheduler.py). Each file is classified by classify_file, in this process
    or in a helper process (classify_file_worker).
    """
    configure_run(settings)
    unit_scale = dataset.metres_per_unit
    halo = halo_in_input_units(settings.neighbour_halo_m, unit_scale)
    footprint_of = footprint_function(dataset, halo)

    announce_run(settings, dataset)
    budget = resource_budget(requested_workers, requested_ram_limit_gb)

    # The tasks still discover spatial neighbours among the dataset's other
    # files. Those neighbours provide context but are not written unless they
    # were also supplied as targets.
    target_paths = [input_path for input_path, _ in tasks]
    neighbours = plan_neighbours(dataset, target_paths, halo, footprint_of)

    cache_workspace: tempfile.TemporaryDirectory[str] | None = None
    try:
        halo_caches: dict[Path, HaloCacheInfo] = {}
        if neighbours.requests:
            cache_workspace = tempfile.TemporaryDirectory(
                prefix="adaptive_ground_halo_"
            )
            halo_caches = prepare_halo_caches(
                neighbours.requests, Path(cache_workspace.name), budget.cpu_slots
            )

        # Workers only need each cache's location and size; the density
        # grids stay in this process, where the scheduler uses them.
        target_caches = {
            target_path: without_density(
                caches_for_target(neighbours.neighbours[target_path], halo_caches)
            )
            for target_path in target_paths
        }

        def estimate(input_path: Path) -> FileMemoryPlan:
            return estimate_target_memory(
                dataset.file(input_path).header,
                neighbours.footprints[input_path],
                halo,
                caches_for_target(neighbours.neighbours[input_path], halo_caches),
                unit_scale,
                (
                    halo_caches[input_path].density
                    if input_path in halo_caches
                    else None
                ),
                settings.block_size,
                settings.block_overlap,
            )

        plan = plan_batch(tasks, estimate, budget)

        def submit(executor, input_path, output_path, threads, window_memory_budget):
            return executor.submit(
                classify_file_worker,
                str(input_path),
                str(output_path),
                target_caches[input_path],
                dataset.file(input_path).header.extent_xy,
                neighbours.footprints[input_path],
                settings,
                unit_scale,
                threads,
                window_memory_budget,
            )

        def run_here(input_path, output_path, window_workers, memory_budget):
            configure_runtime()
            return classify_file(
                dataset.file(input_path),
                output_path,
                window_workers=window_workers,
                memory_budget=memory_budget,
                neighbour_caches=target_caches[input_path],
                target_bounds=dataset.file(input_path).header.extent_xy,
                neighbour_bounds=neighbours.footprints[input_path],
                input_unit_scale=unit_scale,
            )

        run = run_files(tasks, plan, budget, submit=submit, run_here=run_here)
    finally:
        if cache_workspace is not None:
            cache_workspace.cleanup()

    resources = {
        "cpu_slots": budget.cpu_slots,
        "ram_budget_gb": round(budget.memory_bytes / 1024**3, 1),
        "files_at_once": run.files_at_once,
    }
    return run.results, run.failures, resources
