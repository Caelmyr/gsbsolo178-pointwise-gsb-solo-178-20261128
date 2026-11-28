"""Single-thread stitch planning and independent backing-thread verification."""

from math import hypot

import numpy as np

from .colour import luminance_from_frame
from .values import InputError, integer, mapping, rounded, sequence, text_value, value_range

MAX_HOLES = 32
MAX_MATCHINGS = 5_000
POINT_TOLERANCE = 1e-9


def _ordered(a, b):
    return (a, b) if a <= b else (b, a)


def _coordinate(raw, label):
    item = mapping(raw, label)
    x = value_range(item.get("x"), f"{label} x", -10_000, 10_000)
    y = value_range(item.get("y"), f"{label} y", -10_000, 10_000)
    return x, y


def _hole_payload(raw, index):
    item = mapping(raw, "Stitch hole")
    hole_id = text_value(item.get("id") or item.get("hole") or f"H{index + 1}", "Hole identifier", 38)
    x, y = _coordinate(item, f"Hole {hole_id}")
    return hole_id, {"id": hole_id, "x": x, "y": y, "point": (x, y)}


def _holes(order):
    holes = {}
    for index, raw in enumerate(sequence(order, "Stitch holes", 4, MAX_HOLES)):
        hole_id, hole = _hole_payload(raw, index)
        if hole_id in holes:
            raise InputError(f"Hole {hole_id} is listed more than once.")
        holes[hole_id] = hole
    return holes


def _edge_payload(raw, holes, label):
    item = mapping(raw, label)
    raw_ends = item.get("holes") or item.get("ends") or item.get("pair")
    ends = sequence(raw_ends, f"{label} endpoints", 2, 2)
    a = text_value(ends[0], f"{label} endpoint", 38)
    b = text_value(ends[1], f"{label} endpoint", 38)
    if a not in holes or b not in holes:
        raise InputError(f"{label} refers to a hole absent from the work order.")
    if a == b:
        raise InputError(f"{label} must connect two different holes.")
    return _ordered(a, b)


def _edge_length(holes, ends):
    a, b = ends
    return hypot(holes[a]["x"] - holes[b]["x"], holes[a]["y"] - holes[b]["y"])


def _edges(order, holes, label):
    result = {}
    for raw in sequence(order, label, 1, MAX_HOLES * (MAX_HOLES - 1) // 2):
        ends = _edge_payload(raw, holes, label)
        if ends in result:
            raise InputError(f"{label} {ends[0]}–{ends[1]} is repeated.")
        length = _edge_length(holes, ends)
        if length <= 0:
            raise InputError(f"{label} {ends[0]}–{ends[1]} has zero centre-to-centre length.")
        result[ends] = length
    return result


def _front_matching(front, holes):
    if len(front) * 2 != len(holes):
        raise InputError("The front work order must contain one straight stitch for every pair of original holes.")
    used = set()
    ordered = []
    for ends in sorted(front):
        a, b = ends
        if a in used or b in used:
            raise InputError("Each front stitch must use distinct holes; front stitches cannot share a hole.")
        used.update(ends)
        ordered.append(ends)
    if used != set(holes):
        raise InputError("Every original hole must belong to exactly one prescribed front stitch.")
    return ordered


def _label_payload(raw, index):
    item = mapping(raw, "Backing label")
    label_id = text_value(item.get("id") or item.get("label") or f"L{index + 1}", "Label identifier", 38)
    x, y = _coordinate(item, f"Label {label_id}")
    return label_id, {"id": label_id, "x": x, "y": y, "point": (x, y)}


def _labels(order):
    labels = {}
    for index, raw in enumerate(sequence(order, "Backing labels", 0, 80)):
        label_id, label = _label_payload(raw, index)
        if label_id in labels:
            raise InputError(f"Label {label_id} is listed more than once.")
        labels[label_id] = label
    return labels


def _read_point(raw, holes, ends):
    item = mapping(raw, "Thread reading hole")
    if "point" in item:
        point = item["point"]
        coordinates = sequence(point, "Thread reading point", 2, 2)
        return (value_range(coordinates[0], "Thread reading point x", -10_000, 10_000),
                value_range(coordinates[1], "Thread reading point y", -10_000, 10_000))
    if "x" in item and "y" in item:
        return _coordinate(item, "Thread reading hole")
    a, b = ends
    return ((holes[a]["x"] + holes[b]["x"]) / 2.0, (holes[a]["y"] + holes[b]["y"]) / 2.0)


def _read_state(item):
    value = item.get("state", item.get("reading"))
    if value is None:
        return "pending"
    if isinstance(value, bool):
        return "dark" if value else "bright"
    if isinstance(value, str) and value.lower() in {"dark", "bright", "pending", "unknown", "unmeasured"}:
        normalized = value.lower()
        return "pending" if normalized in {"pending", "unknown", "unmeasured"} else normalized
    raise InputError("A thread reading must be dark, bright or pending.")


def _read_payload(raw, holes):
    item = mapping(raw, "Thread reading hole")
    ends = _edge_payload(raw, holes, "Thread reading hole")
    state = _read_state(item)
    return ends, state, _read_point(raw, holes, ends)


def normalize_work_order(payload):
    data = mapping(payload, "Stitch work order")
    holes = _holes(data.get("holes"))
    raw_front = data.get("front_stitches", data.get("front_threads", data.get("front", data.get("front_stitch_order", []))))
    front = _edges(raw_front, holes, "Front stitch")
    raw_back = data.get("back_spans", data.get("allowed_back_spans", data.get("back_edges", data.get("back", []))))
    back = _edges(raw_back, holes, "Allowed back span")
    if any(front_id in back for front_id in front):
        raise InputError("Allowed back spans must not repeat a prescribed front-stitch hole pair.")
    if set(front) & set(back):
        raise InputError("A front stitch and an allowed back span cannot occupy the same hole pair.")
    front_stitches = _front_matching(front, holes)
    labels = _labels(data.get("labels", []))
    reads = {}
    raw_readings = data.get("read_holes", data.get("readings", data.get("reading_holes", data.get("thread_read_holes", []))))
    for raw in sequence(raw_readings, "Thread reading holes", 0, len(back)):
        ends, state, point = _read_payload(raw, holes)
        if ends not in back:
            raise InputError("Every reading hole must identify an allowed back span from the work order.")
        if ends in reads:
            raise InputError(f"Reading hole {ends[0]}–{ends[1]} is repeated.")
        reads[ends] = {"state": state, "point": point}
    if set(reads) != set(back):
        missing = [f"{a}–{b}" for a, b in sorted(set(back) - set(reads))]
        raise InputError("Supply a dark, bright or pending reading for every allowed back-span read hole: " + ", ".join(missing))
    return holes, front, back, front_stitches, labels, reads


def _point_distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def point_on_segment(point, a, b, tolerance=POINT_TOLERANCE):
    px, py = point
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 0:
        return _point_distance(point, a) <= tolerance
    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    if t < -tolerance or t > 1 + tolerance:
        return False
    nearest = (ax + t * dx, ay + t * dy)
    return _point_distance(point, nearest) <= tolerance * max(1.0, hypot(dx, dy))


def labels_blocked_by_edge(ends, holes, labels, tolerance):
    a = holes[ends[0]]["point"]
    b = holes[ends[1]]["point"]
    return tuple(sorted(label_id for label_id, label in labels.items()
                        if point_on_segment(label["point"], a, b, tolerance)))


def _edge_block_map(back, holes, labels, tolerance):
    return {ends: labels_blocked_by_edge(ends, holes, labels, tolerance) for ends in back}


def _native_hole_is_open(frame, hole_id, hole, light, limit):
    x, y = hole["point"]
    ix, iy = int(round(x)), int(round(y))
    if not (0 <= ix < frame.shape[1] and 0 <= iy < frame.shape[0]) or not frame.valid[iy, ix]:
        raise InputError(f"Hole {hole_id} has no measured native stencil evidence.")
    if not np.isfinite(light[iy, ix]) or light[iy, ix] > limit:
        raise InputError(f"Hole {hole_id} is not confirmed by a dark native opening boundary; work cannot start.")


def _collinear(points, tolerance=1e-8):
    first, second = points[0], points[1]
    dx, dy = second[0] - first[0], second[1] - first[1]
    for point in points[2:]:
        cross = dx * (point[1] - first[1]) - dy * (point[0] - first[0])
        if abs(cross) > tolerance * max(1.0, hypot(dx, dy), hypot(point[0] - first[0], point[1] - first[1])):
            return False
    return True


def verify_native_holes(frame, holes, options):
    limit = value_range(options.get("open_limit", 0.28), "Maximum native opening light", 0.0, 1.0)
    light, _ = luminance_from_frame(frame)
    for hole_id, hole in holes.items():
        _native_hole_is_open(frame, hole_id, hole, light, limit)
    points = [hole["point"] for hole in holes.values()]
    if len(points) >= 3 and _collinear(points):
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        left, right = int(round(min(xs))), int(round(max(xs)))
        top, bottom = int(round(min(ys))), int(round(max(ys)))
        left, right = max(0, left), min(frame.shape[1] - 1, right)
        top, bottom = max(0, top), min(frame.shape[0] - 1, bottom)
        if left == right:
            section = light[top:bottom + 1, left]
            supported = frame.valid[top:bottom + 1, left]
        else:
            row = int(round(sum(ys) / len(ys)))
            section = light[row, left:right + 1]
            supported = frame.valid[row, left:right + 1]
        observed = section[supported & np.isfinite(section)]
        if len(observed) and np.all(observed > limit):
            raise InputError("The native stencil section has no dark opening boundary across the requested holes.")
    return limit


def _back_edge_between(back, first, first_port, second, second_port):
    a = first[first_port]
    b = second[second_port]
    return back.get(_ordered(a, b))


def _minimum_front_cycles(front_stitches, back, blocked_map=None):
    """Hamiltonian cycles over front stitches, connected by allowed back spans."""
    n = len(front_stitches)
    full = (1 << n) - 1
    # dp[(mask,last,departure_port)] is the minimum cost after a back span
    # arrived at the opposite port and traversing front stitch last makes
    # departure_port the physical hole from which the next back span leaves.
    dp = {}
    parents = {}
    # The opening front stitch starts at port 0 and arrives at port 1, before
    # any back span is used; its first back span leaves port 1.
    dp[(1, 0, 1)] = 0.0
    parents[(1, 0, 1)] = []
    for mask in range(1, 1 << n):
        for last in range(n):
            if not (mask & (1 << last)):
                continue
            for departure_port in (0, 1):
                state = (mask, last, departure_port)
                if state not in dp:
                    continue
                current_cost = dp[state]
                # State stores the physical port at which the next back span starts.
                for nxt in range(n):
                    if mask & (1 << nxt):
                        continue
                    for next_arrival in (0, 1):
                        edge_cost = _back_edge_between(
                            back, front_stitches[last], departure_port,
                            front_stitches[nxt], next_arrival,
                        )
                        if edge_cost is None:
                            continue
                        key = (mask | (1 << nxt), nxt, 1 - next_arrival)
                        proposed = current_cost + edge_cost
                        if key not in dp or proposed + 1e-10 < dp[key]:
                            dp[key] = proposed
                            parents[key] = [(state, proposed)]
                        elif abs(proposed - dp[key]) <= 1e-10:
                            parents.setdefault(key, []).append((state, proposed))
    minimum = float("inf")
    final_states = []
    for last in range(1, n):
        for departure_port in (0, 1):
            state = (full, last, departure_port)
            if state not in dp:
                continue
            edge_cost = _back_edge_between(back, front_stitches[last], departure_port, front_stitches[0], 0)
            if edge_cost is None:
                continue
            proposed = dp[state] + edge_cost
            if proposed + 1e-10 < minimum:
                minimum = proposed
                final_states = [state]
            elif abs(proposed - minimum) <= 1e-10:
                final_states.append(state)
    if not final_states:
        return [], minimum

    records = []

    def walk(state, chosen, blocked, seen_states):
        if len(records) >= MAX_MATCHINGS:
            return
        mask, last, departure_port = state
        if mask == 1:
            records.append((tuple(sorted(chosen)), tuple(sorted(blocked))))
            return
        for previous, _ in parents.get(state, []):
            if previous in seen_states:
                continue
            prior_mask, prior_last, prior_departure = previous
            a = front_stitches[prior_last][prior_departure]
            b = front_stitches[last][1 - departure_port]
            ends = _ordered(a, b)
            added_labels = blocked_map[ends] if blocked_map is not None else ()
            walk(previous, chosen | {ends}, blocked | set(added_labels), seen_states | {previous})

    for final_state in final_states:
        mask, last, departure_port = final_state
        closure = _ordered(front_stitches[last][departure_port], front_stitches[0][0])
        closure_labels = blocked_map[closure] if blocked_map is not None else ()
        walk(final_state, {closure}, set(closure_labels), {final_state})
    return records, minimum


def minimum_back_matchings(front_stitches, back, blocked_map=None):
    records, minimum = _minimum_front_cycles(front_stitches, back, blocked_map)
    if not records:
        return [], minimum, False
    if blocked_map is not None:
        enriched = []
        for edges, _ in records:
            blocked = tuple(sorted({label for ends in edges for label in blocked_map[ends]}))
            enriched.append((edges, blocked))
        records = enriched
    unique = {}
    for edges, blocked in records:
        physical_holes = [hole for edge in edges for hole in edge]
        if len(edges) != len(front_stitches) or len(physical_holes) != len(set(physical_holes)):
            raise RuntimeError("Internal stitch planning produced a back span that was not a perfect matching.")
        unique.setdefault(blocked, edges)
    return [(edges, blocked) for blocked, edges in unique.items()], minimum, len(records) >= MAX_MATCHINGS


def _raster_line(shape, a, b):
    height, width = shape
    ix0, iy0 = int(round(a[0])), int(round(a[1]))
    ix1, iy1 = int(round(b[0])), int(round(b[1]))
    mask = np.zeros(shape, dtype=bool)
    dx = abs(ix1 - ix0)
    dy = -abs(iy1 - iy0)
    sx = 1 if ix0 < ix1 else -1
    sy = 1 if iy0 < iy1 else -1
    error = dx + dy
    x, y = ix0, iy0
    while True:
        if 0 <= x < width and 0 <= y < height:
            mask[y, x] = True
        if x == ix1 and y == iy1:
            break
        e2 = 2 * error
        if e2 >= dy:
            error += dy
            x += sx
        if e2 <= dx:
            error += dx
            y += sy
    return mask


def _edge_masks(shape, edges, holes):
    mask = np.zeros(shape, dtype=bool)
    for ends in edges:
        mask |= _raster_line(shape, holes[ends[0]]["point"], holes[ends[1]]["point"])
    return mask


def _point_mask(shape, points, radius=0):
    mask = np.zeros(shape, dtype=bool)
    for x, y in points:
        ix, iy = int(round(x)), int(round(y))
        for yy in range(max(0, iy - radius), min(shape[0], iy + radius + 1)):
            for xx in range(max(0, ix - radius), min(shape[1], ix + radius + 1)):
                if (xx - ix) ** 2 + (yy - iy) ** 2 <= radius ** 2:
                    mask[yy, xx] = True
    return mask


def _back_lookup(edges):
    lookup = {}
    for ends in edges:
        lookup.setdefault(ends[0], set()).add(ends[1])
        lookup.setdefault(ends[1], set()).add(ends[0])
    return lookup


def perforation_sequence(front_stitches, back_edges):
    back_at = _back_lookup(back_edges)
    first = front_stitches[0]
    sequence = [first[0], first[1]]
    current = first[1]
    used_front = {first}
    used_back = set()
    while len(used_front) < len(front_stitches):
        choices = {nxt for nxt in back_at.get(current, set()) if _ordered(current, nxt) not in used_back}
        if len(choices) != 1:
            raise InputError("The selected back spans do not form one unambiguous alternating circuit.")
        nxt = choices.pop()
        used_back.add(_ordered(current, nxt))
        sequence.append(nxt)
        current = nxt
        candidates = [ends for ends in front_stitches if ends not in used_front and current in ends]
        if len(candidates) != 1:
            raise InputError("The selected front stitches do not form one unambiguous alternating circuit.")
        front = candidates[0]
        used_front.add(front)
        current = front[1] if front[0] == current else front[0]
        sequence.append(current)
    closure = {nxt for nxt in back_at.get(current, set()) if _ordered(current, nxt) not in used_back}
    if len(closure) != 1 or closure.pop() != first[0]:
        raise InputError("The selected circuit does not return to its starting hole.")
    sequence.append(first[0])
    return sequence


def stitch_plan(frame, options):
    work_order = options.get("work_order", options)
    holes, front, back, front_stitches, labels, _reads = normalize_work_order(work_order)
    tolerance = value_range(options.get("point_tolerance", POINT_TOLERANCE), "Label point tolerance", 1e-12, 10.0)
    open_limit = verify_native_holes(frame, holes, options)
    blocked_map = _edge_block_map(back, holes, labels, tolerance)
    choices, minimum_back_px, truncated = minimum_back_matchings(front_stitches, back, blocked_map)
    if not choices:
        raise InputError("The allowed back spans cannot complete one alternating stitch over every front stitch.")
    front_px = sum(front.values())
    scale = frame.metadata.mm_per_pixel
    option_rows = []
    for option_index, (cycle, blocked) in enumerate(sorted(choices, key=lambda item: (len(item[1]), item[1])), 1):
        all_labels = tuple(sorted(labels))
        protected = tuple(label for label in all_labels if label not in blocked)
        back_px = sum(back[ends] for ends in cycle)
        option_rows.append({
            "option_id": option_index,
            "back_span_pairs": [list(ends) for ends in cycle],
            "blocked_label_ids": list(blocked),
            "protected_label_ids": list(protected),
            "back_thread_length_mm": rounded(back_px * scale, 6),
            "practical_thread_length_mm": rounded((front_px + back_px) * scale, 6),
        })
    selected_index = integer(options.get("selected_option", 1), "Selected minimum-thread option", 1, len(option_rows))
    selected = option_rows[selected_index - 1]
    selected_edges = [tuple(pair) for pair in selected["back_span_pairs"]]
    sequence = perforation_sequence(front_stitches, selected_edges)
    hole_sequence = [{"hole_id": hole_id, "point": list(holes[hole_id]["point"])} for hole_id in sequence]
    stitch_edges = [
        {"side": "front", "holes": list(ends), "length_mm": rounded(front[ends] * scale, 6)}
        for ends in sorted(front)
    ]
    stitch_edges.extend(
        {"side": "back", "holes": list(ends), "length_mm": rounded(back[ends] * scale, 6)}
        for ends in selected_edges
    )
    front_mask = _edge_masks(frame.shape, front, holes)
    back_mask = _edge_masks(frame.shape, selected_edges, holes)
    opening = _point_mask(frame.shape, [hole["point"] for hole in holes.values()])
    label_points = _point_mask(frame.shape, [label["point"] for label in labels.values()], 1)
    report = {
        "title": "Minimum-thread single-circuit stitch plan",
        "annotation": [hole["point"] for hole in holes.values()],
        "statistics": {
            "hole_count": len(holes), "front_stitch_count": len(front),
            "minimum_back_span_count": len(selected_edges),
            "enumerated_protection_choice_count": len(choices),
            "choice_enumeration_truncated": truncated,
            "distinct_protection_choices": len(option_rows),
            "front_thread_length_mm": rounded(front_px * scale, 6),
            "minimum_back_thread_length_mm": rounded(minimum_back_px * scale, 6),
            "practical_thread_length_mm": selected["practical_thread_length_mm"],
            "committed_protected_label_count": len(selected["protected_label_ids"]),
        },
        "work_order": work_order,
        "hole_sequence": hole_sequence,
        "stitch_edges": stitch_edges,
        "minimum_options": option_rows,
        "selected_option": selected,
        "committed_labels": selected["protected_label_ids"],
        "guidance": {
            "hole_ids": sequence,
            "selected_back_span_pairs": selected["back_span_pairs"],
            "practical_thread_length_mm": selected["practical_thread_length_mm"],
            "committed_labels": selected["protected_label_ids"],
            "open_limit": open_limit,
            "grid": list(frame.shape),
            "scale_mm": scale,
        },
        "legend": "Only labels protected by the selected minimum-thread circuit are committed; alternatives are shown for choice but not promised together.",
    }
    return report, {"main": np.zeros(frame.shape, dtype=np.float32), "support": frame.valid,
                    "path": front_mask, "selection": back_mask, "opening": opening, "paper": label_points}


def _union_components(edges):
    adjacency = {}
    for a, b in edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    seen = set()
    components = 0
    for start in adjacency:
        if start in seen:
            continue
        components += 1
        stack = [start]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(adjacency[current])
    return components


def matching_components(front, edges):
    return _union_components(list(front) + list(edges))


def enumerate_perfect_matchings(holes, back, readings=None, limit=MAX_MATCHINGS):
    hole_order = sorted(holes)
    index = {hole_id: i for i, hole_id in enumerate(hole_order)}
    adjacency = [[] for _ in hole_order]
    for a, b in back:
        if readings is not None and readings[(a, b)] == "bright":
            continue
        i, j = index[a], index[b]
        adjacency[i].append(j)
        adjacency[j].append(i)
    matchings = []

    def search(node, paired, chosen):
        if len(matchings) >= limit:
            return
        while node < len(hole_order) and paired & (1 << node):
            node += 1
        if node == len(hole_order):
            matchings.append(tuple(sorted(chosen)))
            return
        for nxt in adjacency[node]:
            if paired & (1 << nxt):
                continue
            bit = (1 << node) | (1 << nxt)
            search(node + 1, paired | bit, chosen | {_ordered(hole_order[node], hole_order[nxt])})

    search(0, 0, set())
    return matchings, len(matchings) >= limit


def enumerate_allowed_matchings(holes, back, readings, limit=MAX_MATCHINGS):
    return enumerate_perfect_matchings(holes, back, readings, limit)


def _sample_read(frame, point, radius, light):
    ix, iy = int(round(point[0])), int(round(point[1]))
    if not (0 <= ix < frame.shape[1] and 0 <= iy < frame.shape[0]) or not frame.valid[iy, ix]:
        return None
    r = integer(radius, "Read-hole sample radius", 0, 20)
    rows = slice(max(0, iy - r), min(frame.shape[0], iy + r + 1))
    cols = slice(max(0, ix - r), min(frame.shape[1], ix + r + 1))
    values = light[rows, cols]
    values = values[np.isfinite(values) & frame.valid[rows, cols]]
    return float(np.median(values)) if len(values) else None


def _resolve_reads(frame, back, holes, supplied_reads, options):
    dark_limit = value_range(options.get("thread_dark_limit", 0.22), "Thread dark luminance limit", 0.0, 1.0)
    radius = integer(options.get("read_radius_px", 0), "Read-hole sample radius", 0, 20)
    light, _ = luminance_from_frame(frame)
    resolved = {}
    rows = []
    for ends in sorted(back):
        reading = supplied_reads[ends]
        if isinstance(reading, str):
            supplied = reading
            point = ((holes[ends[0]]["x"] + holes[ends[1]]["x"]) / 2.0,
                     (holes[ends[0]]["y"] + holes[ends[1]]["y"]) / 2.0)
        else:
            supplied = reading["state"]
            point = reading["point"]
        state, measured = supplied, None
        if supplied == "pending":
            measured = _sample_read(frame, point, radius, light)
            if measured is not None:
                state = "dark" if measured <= dark_limit else "bright"
            else:
                state = "pending"
        rows.append({"back_span": list(ends), "reading_point": list(point), "state": state,
                     "measured_luminance": rounded(measured, 6) if measured is not None else None})
        resolved[ends] = state
    return resolved, rows


def _matching_agrees(edges, readings):
    selected = set(edges)
    return all(
        (state != "dark" or ends in selected) and (state != "bright" or ends not in selected)
        for ends, state in readings.items()
    )


def backing_verification(frame, options):
    guide = mapping(options.get("stitch_plan", options.get("stitch_finding", options)), "Saved stitch plan")
    work_order = guide.get("work_order", options.get("work_order", guide))
    holes, front, back, front_stitches, labels, supplied_reads = normalize_work_order(work_order)
    verify_native_holes(frame, holes, options)
    readings, read_rows = _resolve_reads(frame, back, holes, supplied_reads, options)
    candidates, truncated = enumerate_allowed_matchings(holes, back, readings)
    compatible = [edges for edges in candidates if _matching_agrees(edges, readings)]
    tolerance = value_range(options.get("point_tolerance", POINT_TOLERANCE), "Label point tolerance", 1e-12, 10.0)
    blocked_map = _edge_block_map(back, holes, labels, tolerance)
    committed = tuple(guide.get("committed_labels", guide.get("guidance", {}).get("committed_labels", [])))
    if not all(isinstance(item, str) and item in labels for item in committed):
        raise InputError("The saved plan promises a label absent from the work order.")
    details = []
    all_single = bool(compatible)
    labels_safe = bool(compatible)
    scale = frame.metadata.mm_per_pixel
    for number, edges in enumerate(compatible[:24], 1):
        components = matching_components(front, edges)
        single = components == 1
        blocked = tuple(sorted({label for ends in edges for label in blocked_map[ends]}))
        protected = tuple(label for label in sorted(labels) if label not in blocked)
        all_single &= single
        labels_safe &= single and all(label in protected for label in committed)
        details.append({
            "matching_id": number, "back_span_pairs": [list(ends) for ends in edges],
            "components": components, "single_circuit": single,
            "blocked_label_ids": list(blocked), "protected_label_ids": list(protected),
            "back_thread_length_mm": rounded(sum(back[ends] for ends in edges) * scale, 6),
        })
    dark_edges = tuple(sorted(ends for ends, state in readings.items() if state == "dark"))
    bright_edges = tuple(sorted(ends for ends, state in readings.items() if state == "bright"))
    pending_edges = tuple(sorted(ends for ends, state in readings.items() if state == "pending"))
    verified = bool(compatible) and not truncated and all_single and labels_safe
    reason = (
        "All compatible physical threadings are one alternating circuit and every committed label remains liftable."
        if verified else
        "No actual threading agrees with all measured read holes." if not compatible else
        "One or more compatible threadings split into separate thread pieces." if not all_single else
        "A compatible threading blocks a label that the original plan promised to protect."
    )
    light, _ = luminance_from_frame(frame)
    report = {
        "title": "Backing thread read-hole verification",
        "annotation": [hole["point"] for hole in holes.values()],
        "statistics": {
            "compatible_threading_count": len(compatible),
            "enumeration_truncated": truncated,
            "all_compatible_are_single_circuit": all_single,
            "committed_labels_remain_liftable": labels_safe,
            "dark_read_holes": len(dark_edges), "bright_read_holes": len(bright_edges),
            "pending_read_holes": len(pending_edges), "verified": verified,
        },
        "read_holes": read_rows,
        "compatible_threadings": details,
        "committed_labels": list(committed),
        "decision": {"usable": verified, "reason": reason},
        "legend": "Pending read holes remain unconstrained; verification requires every threading compatible with the actual dark and bright evidence to be one circuit.",
    }
    return report, {"main": np.where(frame.valid, light, np.nan), "support": frame.valid,
                    "path": _edge_masks(frame.shape, front, holes),
                    "selection": _edge_masks(frame.shape, dark_edges, holes),
                    "opening": _edge_masks(frame.shape, bright_edges, holes),
                    "uncertain": _edge_masks(frame.shape, pending_edges, holes)}
