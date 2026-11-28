"""Paper-bridge patch planning and evidence-gated aperture rechecks on one stencil window.

The plan uses only genuinely measured pixels of a single original photo: bright measured
sites are retained paper and dark measured sites are cut openings, split with the same
luminance limit as the ordinary stencil ledger.  Exactly two of three supplied rectangles
may be turned into paper bridges.  The recheck then proves a saved plan against the real
openings visible in another same-grid photo without inventing holes from missing evidence.
"""
from itertools import combinations

import numpy as np
from scipy.ndimage import label

from .spatial import rectangle
from .stencil_window import (
    basic_report,
    box_for,
    box_members,
    native_mask,
    ports_for,
    route_centers,
    validated_bounds,
)
from .values import InputError, integer, mapping, member, rounded, sequence

GAUGE_SIDES = (1, 3, 5)


def _rectangle_mask(payload, shape, name):
    corners = sequence(payload, name, 2, 2)
    ys, xs = rectangle(corners, shape)
    mask = np.zeros(shape, dtype=bool)
    mask[ys, xs] = True
    return mask, [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def _single_pixel(payload, shape, name, bounds):
    points = sequence(payload, name, 1, 1)
    coords = sequence(points[0], name, 2, 2)
    left, top, right, bottom = bounds
    x = integer(coords[0], name + " x", left, right)
    y = integer(coords[1], name + " y", top, bottom)
    return x, y


def _component_at(component_map, point, name):
    x, y = point
    identity = int(component_map[y, x])
    if identity == 0:
        raise InputError(f"{name} must sit on measured retained paper.")
    return identity


def _connected_to(component_map, members, target):
    return bool(np.any(component_map[members] == target))


def _bridge_width(filled, patch, axis):
    """Smallest filled-paper cross-run across the patch along the thickness axis."""
    rows = np.where(patch.any(axis=1))[0]
    cols = np.where(patch.any(axis=0))[0]
    top, bottom = int(rows.min()), int(rows.max())
    left, right = int(cols.min()), int(cols.max())
    widths = []
    if axis == "horizontal":
        # Thickness runs left-right on each transect row.
        for y in range(top, bottom + 1):
            run = 0
            best = 0
            for x in range(left, right + 1):
                if filled[y, x]:
                    run += 1
                    best = max(best, run)
                else:
                    run = 0
            if best:
                widths.append(best)
    else:
        # Thickness runs up-down on each transect column.
        for x in range(left, right + 1):
            run = 0
            best = 0
            for y in range(top, bottom + 1):
                if filled[y, x]:
                    run += 1
                    best = max(best, run)
                else:
                    run = 0
            if best:
                widths.append(best)
    return min(widths, default=0)


def _encode_mask(mask, shape):
    height, width = shape
    rows = []
    for y in range(height):
        runs = []
        x = 0
        line = mask[y]
        while x < width:
            if line[x]:
                start = x
                while x < width and line[x]:
                    x += 1
                runs.append([start, x - 1])
            else:
                x += 1
        if runs:
            rows.append([y, runs])
    return rows


def decode_mask(encoded, shape):
    mask = np.zeros(shape, dtype=bool)
    for row in sequence(encoded, "Stored opening rows", 1, shape[0]):
        entry = sequence(row, "Stored opening row", 2, 2)
        y = integer(entry[0], "Stored opening row index", 0, shape[0] - 1)
        for run in sequence(entry[1], "Stored opening spans", 1, shape[1]):
            span = sequence(run, "Stored opening span", 2, 2)
            left = integer(span[0], "Stored opening start", 0, shape[1] - 1)
            right = integer(span[1], "Stored opening end", left, shape[1] - 1)
            mask[y, left : right + 1] = True
    return mask


def _gauge_reading(openings, ports, side):
    _, path = route_centers(openings, ports, side)
    swept = 0
    if path:
        radius = side // 2
        for x, y in path:
            swept += int(np.count_nonzero(openings[max(0, y - radius) : y + radius + 1,
                                                    max(0, x - radius) : x + radius + 1]))
    return {"gauge_side_px": side, "passes": bool(path), "path_length_centers": len(path),
            "swept_opening_pixels": swept, "path": path}


def patch_plan(frame, options):
    bounds = box_for(frame, options)
    scope, outline = box_members(frame.shape, bounds)
    ports = ports_for(frame, bounds, options)
    light, scope, actual, opening, paper, limit = native_mask(frame, bounds, options)
    components, component_count = label(paper)
    if component_count < 3:
        raise InputError("The window needs an outer frame and two separate measured paper islands.")

    frame_point = _single_pixel(options.get("frame_seed"), frame.shape, "Outer frame point", bounds)
    island_points = [
        _single_pixel(item, frame.shape, f"Paper island {index + 1} point", bounds)
        for index, item in enumerate(sequence(options.get("island_seeds"), "Paper island points", 2, 2))
    ]
    anchor = _component_at(components, frame_point, "Outer frame point")
    island_ids = [_component_at(components, point, f"Paper island {index + 1} point")
                  for index, point in enumerate(island_points)]
    if anchor in island_ids or len(set(island_ids)) != 2:
        raise InputError("The frame and the two paper islands must be three distinct measured paper components.")
    border = np.zeros_like(scope)
    left, top, right, bottom = bounds
    border[top, left : right + 1] = True
    border[bottom, left : right + 1] = True
    border[top : bottom + 1, left] = True
    border[top : bottom + 1, right] = True
    if not np.any(components[border] == anchor):
        raise InputError("The outer frame point must belong to the paper component on the window border.")

    objective = member(options.get("objective", "reinforce"), ("reinforce", "opening"), "Patch objective")
    raw_candidates = sequence(options.get("patch_candidates"), "Patch candidate rectangles", 3, 3)
    patches = []
    for index, raw in enumerate(raw_candidates):
        record = mapping(raw, f"Patch candidate {index + 1}")
        patch, patch_bounds = _rectangle_mask(record.get("rectangle"), frame.shape,
                                              f"Patch candidate {index + 1} rectangle")
        if np.any(patch & ~scope):
            raise InputError(f"Patch candidate {index + 1} must lie inside the stencil window.")
        thickness_axis = member(record.get("thickness_axis", "horizontal"),
                                ("horizontal", "vertical"),
                                f"Patch candidate {index + 1} thickness axis")
        fillable = patch & opening
        if not np.any(fillable):
            raise InputError(f"Patch candidate {index + 1} contains no measured cut opening to convert to paper.")
        if np.any(patch & ~actual):
            raise InputError(f"Patch candidate {index + 1} contains unmeasured original pixels; only measured openings may be filled.")
        patches.append({"index": index, "mask": patch, "bounds": patch_bounds,
                        "axis": thickness_axis, "fillable": fillable})

    base_paper = paper.copy()
    candidates = []
    for chosen in combinations(range(3), 2):
        filled = base_paper.copy()
        adopted_rectangles = []
        bridge_details = []
        for index in chosen:
            patch = patches[index]
            filled |= patch["fillable"]
            adopted_rectangles.append({"candidate": index, "rectangle_xyxy": patch["bounds"],
                                       "thickness_axis": patch["axis"]})
        planned_components, _ = label(filled)
        joined_islands = [_connected_to(planned_components, filled & (components == island_id), anchor)
                          for island_id in island_ids]
        entry_open = opening[tuple(reversed(ports[0]))]
        exit_open = opening[tuple(reversed(ports[1]))]
        gauge = _gauge_reading(~filled & scope, ports, 1)
        feasible = all(joined_islands) and entry_open and exit_open and gauge["passes"]
        detail = {
            "candidate_pair": list(chosen),
            "patches": adopted_rectangles,
            "islands_joined_to_frame": joined_islands,
            "entry_exit_remain_open": bool(entry_open and exit_open),
            "one_cell_gauge_pass": gauge["passes"],
            "feasible": feasible,
        }
        if feasible:
            planned_opening = scope & ~filled
            widths = []
            for index in chosen:
                patch = patches[index]
                width = _bridge_width(filled, patch["mask"], patch["axis"])
                widths.append(width)
                bridge_details.append({"candidate": index, "rectangle_xyxy": patch["bounds"],
                                       "thickness_axis": patch["axis"], "cross_thickness_px": width})
            largest = next((side for side in reversed(GAUGE_SIDES)
                            if _gauge_reading(planned_opening, ports, side)["passes"]), 0)
            detail.update({"bridges": bridge_details, "narrow_bridge_width_px": min(widths),
                           "bridge_widths_px": widths, "largest_gauge_side_px": int(largest)})
        candidates.append(detail)

    feasible_options = [item for item in candidates if item["feasible"]]
    if not feasible_options:
        failures = []
        for item in candidates:
            reasons = []
            if not all(item["islands_joined_to_frame"]):
                reasons.append("an island is not joined to the outer frame by four-neighbour paper")
            if not item["entry_exit_remain_open"]:
                reasons.append("the entry or exit original pixel is filled")
            if not item["one_cell_gauge_pass"]:
                reasons.append("no one-cell gauge route remains between entry and exit")
            failures.append({"candidate_pair": item["candidate_pair"], "failed_conditions": reasons})
        return {
            "title": "Stencil window patch plan", "annotation": outline, "ports": ports,
            "statistics": basic_report(scope, actual, opening, paper),
            "decision": {"usable": False, "objective": objective,
                         "reason": "No pair of the three patch rectangles satisfies every plan condition."},
            "candidate_review": failures,
            "legend": "No patch was adopted because each two-rectangle combination fails a stated plan condition.",
        }, {"main": np.where(actual, light, np.nan), "support": actual, "opening": opening,
            "paper": paper, "uncertain": scope & ~actual}

    if objective == "reinforce":
        ranked = sorted(feasible_options,
                        key=lambda item: (-item["narrow_bridge_width_px"], -item["largest_gauge_side_px"],
                                          item["candidate_pair"]))
    else:
        ranked = sorted(feasible_options,
                        key=lambda item: (-item["largest_gauge_side_px"], -item["narrow_bridge_width_px"],
                                          item["candidate_pair"]))
    winner = ranked[0]
    tied = [item["candidate_pair"] for item in ranked
            if (objective == "reinforce" and item["narrow_bridge_width_px"] == winner["narrow_bridge_width_px"]
                and item["largest_gauge_side_px"] == winner["largest_gauge_side_px"])
            or (objective == "opening" and item["largest_gauge_side_px"] == winner["largest_gauge_side_px"]
                and item["narrow_bridge_width_px"] == winner["narrow_bridge_width_px"])]
    chosen_indices = winner["candidate_pair"]
    adopted = base_paper.copy()
    patch_overlay = np.zeros(frame.shape, dtype=bool)
    for index in chosen_indices:
        adopted |= patches[index]["fillable"]
        patch_overlay |= patches[index]["mask"]
    planned_opening = scope & ~adopted
    gauge_table = [_gauge_reading(planned_opening, ports, side) for side in GAUGE_SIDES]
    stats = basic_report(scope, actual, opening, paper)
    stats.update({
        "objective": objective,
        "adopted_patch_candidates": chosen_indices,
        "narrow_bridge_width_px": winner["narrow_bridge_width_px"],
        "largest_gauge_side_px": winner["largest_gauge_side_px"],
        "planned_open_pixels": int(planned_opening.sum()),
        "filled_opening_pixels": int(patch_overlay.sum()),
    })
    guidance = {
        "kind": "stencil-patch-plan",
        "bounds_xyxy": bounds, "grid": list(frame.shape),
        "orientation": frame.metadata.orientation,
        "scale_mm": frame.metadata.mm_per_pixel, "open_limit": limit, "ports": ports,
        "objective": objective, "adopted_candidates": chosen_indices,
        "adopted_bridges": winner["bridges"],
        "planned_open_runs": _encode_mask(planned_opening, frame.shape),
        "native_open_pixels": int(opening.sum()),
        "native_paper_pixels": int(paper.sum()),
        "window_pixels": int(scope.sum()),
        "observed_pixels": int(actual.sum()),
    }
    return {
        "title": "Stencil window patch plan", "annotation": outline, "ports": ports,
        "statistics": stats, "guidance": guidance,
        "adopted_bridges": winner["bridges"],
        "candidate_review": [{"candidate_pair": item["candidate_pair"], "feasible": item["feasible"],
                              "narrow_bridge_width_px": item.get("narrow_bridge_width_px"),
                              "largest_gauge_side_px": item.get("largest_gauge_side_px")}
                             for item in candidates],
        "gauge_checks": [{key: value for key, value in row.items() if key != "path"} for row in gauge_table],
        "equivalent_pairs": tied,
        "decision": {"usable": True, "objective": objective,
                     "reason": "Two measured rectangles were adopted; both islands reach the frame and a one-cell gauge still travels entry to exit."},
        "legend": "Only measured dark openings inside the two adopted rectangles become retained paper; the planned opening is stored for an aperture recheck.",
    }, {"main": np.where(actual, light, np.nan), "support": actual, "opening": planned_opening,
        "paper": adopted, "patch": patch_overlay, "uncertain": scope & ~actual}


def aperture_evidence_recheck(current, source, options):
    guide = options.get("stencil_finding")
    if not isinstance(guide, dict) or guide.get("kind") != "stencil-patch-plan":
        raise InputError("Select a saved stencil window patch plan from the Stencil window ledger.")
    if guide.get("grid") != list(source.shape) or guide.get("orientation") != source.metadata.orientation:
        raise InputError("Select the older original used to save this stencil window.")
    if abs(current.metadata.mm_per_pixel / source.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the pixel spacing of the saved stencil geometry.")
    if current.shape != source.shape or current.metadata.orientation != source.metadata.orientation:
        raise InputError("Use stencil exposures on the same detector raster and orientation.")
    bounds = validated_bounds(source, guide.get("bounds_xyxy"))
    ports = ports_for(source, bounds, guide)
    scope, outline = box_members(current.shape, bounds)
    light, scope, actual, live_opening, live_paper, limit = native_mask(current, bounds, guide)
    saved_opening = decode_mask(guide.get("planned_open_runs"), current.shape) & scope

    evidence = saved_opening & live_opening
    missing_evidence = scope & ~actual
    # A possible through-hole is a confirmed hole now, or a stored opening whose pixel
    # this photo simply did not measure. Stored openings measured as paper stay blocked.
    potential = evidence | (saved_opening & missing_evidence)
    new_opening = live_opening & ~saved_opening
    blocked_saved = saved_opening & actual & ~live_opening

    side = integer(options.get("gauge_side", 5), "Original square gauge width", 1, 17)
    if side not in GAUGE_SIDES:
        raise InputError("Only square gauge widths of 1, 3 or 5 cells are checked here.")
    readings = []
    selected_path = []
    for candidate in GAUGE_SIDES:
        reading = _gauge_reading(evidence, ports, candidate)
        readings.append(reading)
        if candidate == side:
            selected_path = reading["path"]
    potential_fit, potential_path = route_centers(potential, ports, side)

    confirmed = next(row for row in readings if row["gauge_side_px"] == side)
    if confirmed["passes"]:
        status = "verified"
        reason = "Every gauge cell along the route is a stored planned opening and a measured through-hole in this photo."
    elif potential_path:
        status = "evidence_pending"
        reason = "A route exists only where this photo did not measure the stored opening pixels; new evidence is required."
    else:
        status = "cannot_verify"
        reason = "No entry-to-exit route exists even if unmeasured stored openings were treated as possible through-holes."

    path_cells = np.zeros(current.shape, dtype=bool)
    route_for_overlay = selected_path if selected_path else potential_path
    if route_for_overlay:
        radius = side // 2
        for x, y in route_for_overlay:
            path_cells[max(0, y - radius) : y + radius + 1,
                       max(0, x - radius) : x + radius + 1] = True
    pending_cells = (path_cells & saved_opening & missing_evidence) if status == "evidence_pending" else np.zeros_like(scope)
    pending_samples = [[int(x), int(y)] for y, x in zip(*np.where(pending_cells))][:40]
    missing_on_potential = potential_fit & missing_evidence
    missing_samples = [[int(x), int(y)] for y, x in zip(*np.where(missing_on_potential))][:40]

    stats = {
        "window_pixels": int(guide.get("window_pixels", scope.sum())),
        "observed_pixels": int(actual.sum()),
        "original_coverage": rounded(actual.sum() / scope.sum(), 5) if scope.sum() else None,
        "native_open_pixels": int(live_opening.sum()),
        "native_paper_pixels": int(live_paper.sum()),
        "saved_planned_open_pixels": int(saved_opening.sum()),
        "confirmed_open_pixels": int(evidence.sum()),
        "saved_open_blocked_pixels": int(blocked_saved.sum()),
        "newly_opened_pixels": int(new_opening.sum()),
        "unmeasured_window_pixels": int(missing_evidence.sum()),
        "gauge_side_px": side,
        "gauge_side_mm": rounded(side * current.metadata.mm_per_pixel, 8),
        "recheck_status": status,
        "potential_one_pixel_centers": int(potential_fit.sum()),
    }
    check_rows = [{key: value for key, value in row.items() if key != "path"} for row in readings]
    return {
        "title": "Aperture clearance evidence recheck", "annotation": outline, "ports": ports,
        "path": selected_path, "statistics": stats, "gauge_checks": check_rows,
        "missing_evidence_samples": missing_samples,
        "pending_route_missing_samples": pending_samples,
        "decision": {"usable": status == "verified", "status": status, "reason": reason},
        "legend": "A gauge cell counts only when it is inside the saved planned opening and is a measured through-hole in the current photo.",
    }, {"main": np.where(actual, light, np.nan), "support": actual, "opening": evidence,
        "selection": evidence, "saved_opening": saved_opening, "new_opening": new_opening,
        "blocked": blocked_saved, "path": path_cells, "uncertain": missing_evidence}
