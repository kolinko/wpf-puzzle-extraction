#!/usr/bin/env python3
"""
Grid detection module. Finds puzzle grids in page images.

Strategy:
1. Find cell size via autocorrelation (lower-right quadrant)
2. For each possible grid phase (x0, y0), score how well a regular grid
   at (x0 + n*cell_w, y0 + m*cell_h) aligns with dark pixel runs
3. Find distinct high-scoring phase regions (= separate puzzle grids)
4. For each grid: validate intersections, extend edges, extract cells
"""
from PIL import Image, ImageDraw
import os
from collections import Counter


def autocorrelate(profile, min_lag=18, max_lag=60):
    """Find the strongest periodic spacing in a 1D profile."""
    n = len(profile)
    mean = sum(profile) / n
    centered = [p - mean for p in profile]
    best_lag, best_corr = 0, 0
    for lag in range(min_lag, max_lag):
        corr = sum(centered[i] * centered[i + lag] for i in range(n - lag))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    return best_lag


def score_grid_line(pixels, pos, axis, start, end, W, H, thresh=220):
    """Score a single candidate grid line by counting dark pixels along it."""
    count = 0
    if axis == 'v':
        if pos < 0 or pos >= W:
            return 0
        for y in range(max(0, start), min(H, end)):
            if pixels[pos, y] < thresh:
                count += 1
    else:
        if pos < 0 or pos >= H:
            return 0
        for x in range(max(0, start), min(W, end)):
            if pixels[x, pos] < thresh:
                count += 1
    return count


def find_grid_extent(pixels, W, H, phase, cell_size, axis,
                     scan_start, scan_end, cross_start, cross_end,
                     thresh=220, min_line_density=0.15,
                     require_continuous_run=True):
    """Find the extent (first and last line) of a grid in one dimension."""
    lines = []
    n = 0
    max_pos = (W if axis == 'v' else H)
    while True:
        pos = phase + n * cell_size
        if pos > scan_end:
            break
        if pos >= scan_start:
            best_pos = pos
            best_score = 0
            for offset in range(-2, 3):
                adj = pos + offset
                if 0 <= adj < max_pos:
                    s = score_grid_line(pixels, adj, axis,
                                        cross_start, cross_end, W, H, thresh)
                    if s > best_score:
                        best_score = s
                        best_pos = adj

            span = cross_end - cross_start
            if best_score > span * min_line_density:
                if require_continuous_run:
                    max_run = _max_dark_run(pixels, best_pos, axis,
                                            cross_start, cross_end, W, H, thresh)
                    near_edge = (best_pos < cell_size or
                                 best_pos > max_pos - cell_size)
                    min_run_pct = 0.12 if near_edge else 0.25
                    if max_run >= span * min_run_pct:
                        lines.append(best_pos)
                else:
                    lines.append(best_pos)
        n += 1
    return lines


def _max_dark_run(pixels, pos, axis, start, end, W, H, thresh):
    """Find the longest continuous dark run along a line."""
    max_run = cur_run = 0
    if axis == 'v':
        if pos < 0 or pos >= W:
            return 0
        for y in range(max(0, start), min(H, end)):
            if pixels[pos, y] < thresh:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 0
    else:
        if pos < 0 or pos >= H:
            return 0
        for x in range(max(0, start), min(W, end)):
            if pixels[x, pos] < thresh:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 0
    return max_run


def _has_dark_at(pixels, vx, hy, W, H, thresh=200, radius=3):
    """Check if there's a dark pixel within radius of intersection point."""
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = vx + dx, hy + dy
            if 0 <= x < W and 0 <= y < H and pixels[x, y] < thresh:
                return True
    return False


def validate_intersections(pixels, v_lines, h_lines, W, H,
                           thresh=200, min_ratio=0.3):
    """Remove lines that don't form actual grid crossings.

    At each intersection of a V-line and H-line, check for dark pixels.
    Lines with too few valid crossings are removed.
    """
    if len(v_lines) < 3 or len(h_lines) < 3:
        return v_lines, h_lines

    # Score V-lines by crossing count with H-lines
    valid_v = []
    for vx in v_lines:
        crossings = sum(1 for hy in h_lines
                        if _has_dark_at(pixels, vx, hy, W, H, thresh))
        if crossings >= len(h_lines) * min_ratio:
            valid_v.append(vx)

    if len(valid_v) < 3:
        return v_lines, h_lines

    # Score H-lines against valid V-lines
    valid_h = []
    for hy in h_lines:
        crossings = sum(1 for vx in valid_v
                        if _has_dark_at(pixels, vx, hy, W, H, thresh))
        if crossings >= len(valid_v) * min_ratio:
            valid_h.append(hy)

    if len(valid_h) < 3:
        return v_lines, h_lines

    return valid_v, valid_h


def try_extend_grid(pixels, lines, cell_size, axis, W, H,
                    cross_start, cross_end, perp_lines,
                    thresh=220, min_density=0.18, min_cross_ratio=0.5):
    """Try extending grid by one line at each end (edge recovery).

    Only extends if the new line:
    1. Has sufficient dark pixel density
    2. Has cross-pattern intersections with enough perpendicular lines
    """
    max_pos = W if axis == 'v' else H
    extended = list(lines)

    for end in ['start', 'end']:
        if end == 'start':
            candidate = lines[0] - cell_size
        else:
            candidate = lines[-1] + cell_size

        if candidate < 0 or candidate >= max_pos:
            continue

        best_pos = candidate
        best_score = 0
        for offset in range(-3, 4):
            adj = candidate + offset
            if 0 <= adj < max_pos:
                s = score_grid_line(pixels, adj, axis,
                                    cross_start, cross_end, W, H, thresh)
                if s > best_score:
                    best_score = s
                    best_pos = adj

        span = cross_end - cross_start
        if best_score <= span * min_density:
            continue

        # Verify crossings with perpendicular lines
        if perp_lines:
            if axis == 'v':
                crossings = sum(1 for hy in perp_lines
                                if _has_dark_at(pixels, best_pos, hy, W, H))
            else:
                crossings = sum(1 for vx in perp_lines
                                if _has_dark_at(pixels, vx, best_pos, W, H))
            if crossings < len(perp_lines) * min_cross_ratio:
                continue

        if end == 'start':
            extended.insert(0, best_pos)
        else:
            extended.append(best_pos)

    return extended


def classify_cell_basic(pixels, x1, y1, x2, y2):
    """Basic cell classification by pixel density."""
    m = 3
    x1, y1, x2, y2 = x1 + m, y1 + m, x2 - m, y2 - m
    if x2 <= x1 or y2 <= y1:
        return '?'
    total = dark = grey = 0
    for y in range(y1, y2):
        for x in range(x1, x2):
            v = pixels[x, y]
            total += 1
            if v < 80:
                dark += 1
            elif v < 200:
                grey += 1
    if total == 0:
        return '?'
    dr, gr = dark / total, grey / total
    if gr > 0.3:
        return '#'
    elif dr > 0.03:
        return '*'
    else:
        return '.'


def find_best_phase(pixels, W, H, cell_size, axis, scan_start, scan_end,
                    cross_start, cross_end, thresh=220):
    """Find the phase (offset 0..cell_size-1) that maximizes grid line scores."""
    best_phase = 0
    best_score = 0

    max_pos = W if axis == 'v' else H
    for phase in range(cell_size):
        score = 0
        pos = scan_start + phase
        while pos <= min(scan_end, max_pos - 1):
            score += score_grid_line(pixels, pos, axis,
                                     cross_start, cross_end, W, H, thresh)
            pos += cell_size
        if score > best_score:
            best_score = score
            best_phase = scan_start + phase

    return best_phase % cell_size, best_score


def detect_grids(img_path, output_dir):
    """
    Detect all puzzle grids in a page image.

    Returns list of grid dicts, each with:
      cell_w, cell_h, h_lines, v_lines, rows, cols,
      crude_map, composite_path, overlay_path, tile_dir, img_path
    """
    img = Image.open(img_path).convert('L')
    W, H = img.size
    pixels = img.load()

    os.makedirs(output_dir, exist_ok=True)

    THRESH = 220

    # Step 1: Find cell size via autocorrelation (lower-right quadrant)
    x_lo, x_hi = W // 3, W
    y_lo, y_hi = H // 3, H

    row_profile = [sum(1 for x in range(x_lo, x_hi) if pixels[x, y] < THRESH)
                   for y in range(y_lo, y_hi)]
    col_profile = [sum(1 for y in range(y_lo, y_hi) if pixels[x, y] < THRESH)
                   for x in range(x_lo, x_hi)]

    cell_h = autocorrelate(row_profile)
    cell_w = autocorrelate(col_profile)
    global_cell_w, global_cell_h = cell_w, cell_h

    if cell_w == 0 or cell_h == 0:
        return []

    # If cell_w and cell_h differ significantly, the page may have puzzles
    # with different cell sizes. Try both as separate candidates.
    cell_size_candidates = [(cell_w, cell_h)]
    if cell_w > 0 and cell_h > 0:
        ratio = max(cell_w, cell_h) / min(cell_w, cell_h)
        if ratio > 1.5:
            larger = max(cell_w, cell_h)
            smaller = min(cell_w, cell_h)
            cell_size_candidates = [(larger, larger), (smaller, smaller)]

    grids_found = []

    for cell_w, cell_h in cell_size_candidates:

        # Step 2: Scan horizontal bands to find distinct grid phases
        band_height = max(150, cell_h * 5)
        band_step = max(50, cell_h * 2)

        grid_regions = []

        for y_start in range(int(H * 0.1), H - band_height, band_step):
            y_end = min(y_start + band_height, H)

            v_phase, v_score = find_best_phase(
                pixels, W, H, cell_w, 'v',
                W // 3, W, y_start, y_end, THRESH)

            h_phase, h_score = find_best_phase(
                pixels, W, H, cell_h, 'h',
                y_start, y_end, W // 3, W, THRESH)

            if v_score > band_height * 2 and h_score > (W - W // 3) * 0.5:
                grid_regions.append((y_start, y_end, v_phase, h_phase, v_score))

        # Step 3: Cluster by V-phase
        if not grid_regions:
            continue

        phase_groups = []
        for region in grid_regions:
            y_start, y_end, v_phase, h_phase, v_score = region
            placed = False
            for group in phase_groups:
                if abs(group[0][2] - v_phase) <= max(3, cell_w * 0.15):
                    group.append(region)
                    placed = True
                    break
            if not placed:
                phase_groups.append([region])

        for gi, group in enumerate(phase_groups):
            v_phases = [r[2] for r in group]
            h_phases = [r[3] for r in group]
            v_phase = Counter(v_phases).most_common(1)[0][0]

            distinct_h_phases = []
            for hp in h_phases:
                if not any(abs(hp - dhp) <= max(3, cell_h * 0.15)
                           for dhp in distinct_h_phases):
                    distinct_h_phases.append(hp)

            y_min = min(r[0] for r in group)
            y_max = max(r[1] for r in group)

            v_lines = find_grid_extent(
                pixels, W, H, v_phase, cell_w, 'v',
                0, W, y_min, y_max, THRESH, min_line_density=0.1)

            if len(v_lines) < 3:
                continue

            x_min, x_max = v_lines[0], v_lines[-1]

            for h_phase in distinct_h_phases:
                h_lines = find_grid_extent(
                    pixels, W, H, h_phase, cell_h, 'h',
                    0, H, x_min, x_max, THRESH, min_line_density=0.1)

                if len(h_lines) < 3:
                    continue

                # Split H lines by gaps, then by content (empty bands)
                h_groups = _split_by_gaps(h_lines, cell_h, max_gap_cells=2)
                h_groups_refined = []
                for hg in h_groups:
                    sub = _split_by_content(hg, cell_h, pixels, W, H,
                                            x_min, x_max, THRESH)
                    h_groups_refined.extend(sub)
                h_groups = h_groups_refined

                for hg in h_groups:
                    if len(hg) < 3:
                        continue

                    trimmed_v = find_grid_extent(
                        pixels, W, H, v_phase, cell_w, 'v',
                        v_lines[0], v_lines[-1] + 1,
                        hg[0], hg[-1], THRESH, min_line_density=0.1)

                    if len(trimmed_v) < 3:
                        trimmed_v = v_lines

                    v_groups = _split_by_gaps(trimmed_v, cell_w, max_gap_cells=2)

                    for vg in v_groups:
                        if len(vg) < 3:
                            continue

                        valid_v, valid_h = validate_intersections(
                            pixels, vg, hg, W, H,
                            thresh=200, min_ratio=0.3)

                        if len(valid_v) < 3 or len(valid_h) < 3:
                            continue

                        valid_v = try_extend_grid(
                            pixels, valid_v, cell_w, 'v', W, H,
                            valid_h[0], valid_h[-1], valid_h, THRESH)
                        valid_h = try_extend_grid(
                            pixels, valid_h, cell_h, 'h', W, H,
                            valid_v[0], valid_v[-1], valid_v, THRESH)

                        grids_found.append({
                            'v_lines': valid_v,
                            'h_lines': valid_h,
                            'rows': len(valid_h) - 1,
                            'cols': len(valid_v) - 1,
                            'v_phase': v_phase,
                            '_priority': 0,  # Main pass: highest priority
                        })

        # Fallback: relaxed continuous run, limited V-scan, H-line run filter
        for gi, group in enumerate(phase_groups):
            v_phases = [r[2] for r in group]
            h_phases = [r[3] for r in group]
            v_phase = Counter(v_phases).most_common(1)[0][0]
            distinct_h_phases = []
            for hp in h_phases:
                if not any(abs(hp - dhp) <= max(3, cell_h * 0.15)
                           for dhp in distinct_h_phases):
                    distinct_h_phases.append(hp)
            y_min = min(r[0] for r in group)
            y_max = max(r[1] for r in group)

            # Limit V-line scan to exclude text areas (typically left quarter)
            v_scan_start = max(0, int(W * 0.25))
            v_lines = find_grid_extent(
                pixels, W, H, v_phase, cell_w, 'v',
                v_scan_start, W, y_min, y_max, THRESH, 0.08, False)
            if len(v_lines) < 3:
                # Also try the full range as last resort
                v_lines = find_grid_extent(
                    pixels, W, H, v_phase, cell_w, 'v',
                    0, W, y_min, y_max, THRESH, 0.08, False)
            if len(v_lines) < 3:
                continue
            x_min, x_max = v_lines[0], v_lines[-1]
            for h_phase in distinct_h_phases:
                h_lines = find_grid_extent(
                    pixels, W, H, h_phase, cell_h, 'h',
                    0, H, x_min, x_max, THRESH, 0.08, False)
                if len(h_lines) < 3:
                    continue

                # Post-filter: remove H-lines with tiny continuous dark runs
                # (ghost lines from scattered content between stacked puzzles)
                span = max(1, x_max - x_min)
                filtered_h = []
                for hy in h_lines:
                    max_run = _max_dark_run(pixels, hy, 'h',
                                            x_min, x_max, W, H, THRESH)
                    if max_run >= span * 0.10:
                        filtered_h.append(hy)
                h_lines = filtered_h
                if len(h_lines) < 3:
                    continue

                # Split H lines by gaps, then by content
                h_groups = _split_by_gaps(h_lines, cell_h, max_gap_cells=2)
                h_groups_refined = []
                for hg in h_groups:
                    sub = _split_by_content(hg, cell_h, pixels, W, H,
                                            x_min, x_max, THRESH)
                    h_groups_refined.extend(sub)
                h_groups = h_groups_refined

                for hg in h_groups:
                    if len(hg) < 3:
                        continue
                    trimmed_v = find_grid_extent(
                        pixels, W, H, v_phase, cell_w, 'v',
                        v_lines[0], v_lines[-1] + 1,
                        hg[0], hg[-1], THRESH, 0.08, False)
                    if len(trimmed_v) < 3:
                        trimmed_v = v_lines

                    v_groups = _split_by_gaps(trimmed_v, cell_w, max_gap_cells=2)
                    for vg in v_groups:
                        if len(vg) < 3:
                            continue

                        valid_v, valid_h = validate_intersections(
                            pixels, vg, hg, W, H,
                            thresh=200, min_ratio=0.25)

                        if len(valid_v) < 3 or len(valid_h) < 3:
                            continue

                        valid_v = try_extend_grid(
                            pixels, valid_v, cell_w, 'v', W, H,
                            valid_h[0], valid_h[-1], valid_h, THRESH)
                        valid_h = try_extend_grid(
                            pixels, valid_h, cell_h, 'h', W, H,
                            valid_v[0], valid_v[-1], valid_v, THRESH)

                        grids_found.append({
                            'v_lines': valid_v,
                            'h_lines': valid_h,
                            'rows': len(valid_h) - 1,
                            'cols': len(valid_v) - 1,
                            'v_phase': v_phase,
                            '_priority': 1,  # Fallback: lower priority
                        })

    # Border rectangle detection for faint-line puzzles (e.g. p12, p13)
    # Also finds grids with dotted lines if they have solid borders (e.g. p2 Shikaku)
    rects = _find_border_rect(pixels, W, H)
    for (rx1, ry1, rx2, ry2) in rects:
        # Skip border rects that overlap with already-found grids
        overlaps_existing = False
        for g in grids_found:
            gx1, gy1 = g['v_lines'][0], g['h_lines'][0]
            gx2, gy2 = g['v_lines'][-1], g['h_lines'][-1]
            ox = max(0, min(rx2, gx2) - max(rx1, gx1))
            oy = max(0, min(ry2, gy2) - max(ry1, gy1))
            rect_area = (rx2 - rx1) * (ry2 - ry1)
            if rect_area > 0 and (ox * oy) / rect_area > 0.1:
                overlaps_existing = True
                break
        if overlaps_existing:
            continue

        rect_w = rx2 - rx1
        rect_h = ry2 - ry1
        # Find cell size within this rectangle via autocorrelation
        rect_row = [sum(1 for x in range(rx1, rx2) if pixels[x, y] < 200)
                    for y in range(ry1, ry2)]
        rect_col = [sum(1 for y in range(ry1, ry2) if pixels[x, y] < 200)
                    for x in range(rx1, rx2)]
        rcell_h = autocorrelate(rect_row, min_lag=18, max_lag=min(60, rect_h // 3))
        rcell_w = autocorrelate(rect_col, min_lag=18, max_lag=min(60, rect_w // 3))

        # Try multiple cell size candidates:
        # local autocorrelation, global autocorrelation, existing grid sizes,
        # and cross-products (e.g. local_w with global_h)
        all_cw = set()
        all_ch = set()
        candidates = set()
        if rcell_w > 0 and rcell_h > 0:
            candidates.add((rcell_w, rcell_h))
            all_cw.add(rcell_w)
            all_ch.add(rcell_h)
        if global_cell_w > 0 and global_cell_h > 0:
            candidates.add((global_cell_w, global_cell_h))
            all_cw.add(global_cell_w)
            all_ch.add(global_cell_h)
            larger = max(global_cell_w, global_cell_h)
            smaller = min(global_cell_w, global_cell_h)
            candidates.add((larger, larger))
            candidates.add((smaller, smaller))
        # Use cell sizes from already-detected grids as candidates
        for g in grids_found:
            gw = round((g['v_lines'][-1] - g['v_lines'][0]) / max(1, len(g['v_lines']) - 1))
            gh = round((g['h_lines'][-1] - g['h_lines'][0]) / max(1, len(g['h_lines']) - 1))
            if gw > 0 and gh > 0:
                candidates.add((gw, gh))
                all_cw.add(gw)
                all_ch.add(gh)
        # Add cross-products: every width with every height
        for cw in all_cw:
            for ch in all_ch:
                candidates.add((cw, ch))

        best_grid = None
        best_score = -1
        for cw, ch in candidates:
            # Build evenly-spaced grid lines from border + cell size
            vl = [rx1]
            x = rx1 + cw
            while x < rx2 - cw // 2:
                vl.append(x)
                x += cw
            vl.append(rx2)
            hl = [ry1]
            y = ry1 + ch
            while y < ry2 - ch // 2:
                hl.append(y)
                y += ch
            hl.append(ry2)
            if len(vl) < 3 or len(hl) < 3:
                continue
            rows = len(hl) - 1
            cols = len(vl) - 1
            # Score by squareness + darkness + match with existing grids
            squareness = min(rows, cols) / max(rows, cols)
            # Check average darkness along proposed V-lines (within border)
            v_dark = 0
            for vx in vl[1:-1]:  # Skip border lines themselves
                v_dark += score_grid_line(pixels, vx, 'v', ry1, ry2, W, H, THRESH)
            h_dark = 0
            for hy in hl[1:-1]:
                h_dark += score_grid_line(pixels, hy, 'h', rx1, rx2, W, H, THRESH)
            total_internal = max(1, (len(vl) - 2) + (len(hl) - 2))
            avg_dark = (v_dark + h_dark) / total_internal if total_internal > 0 else 0
            span = max(rect_w, rect_h)
            dark_ratio = avg_dark / span if span > 0 else 0
            # Bonus for matching cell sizes from existing grids on same page
            match_bonus = 0
            for g in grids_found:
                gcw = round((g['v_lines'][-1] - g['v_lines'][0]) / max(1, len(g['v_lines']) - 1))
                gch = round((g['h_lines'][-1] - g['h_lines'][0]) / max(1, len(g['h_lines']) - 1))
                if abs(cw - gcw) <= 3 and abs(ch - gch) <= 3:
                    match_bonus = 0.3
                    break
            score = squareness * 0.5 + dark_ratio * 0.2 + match_bonus
            if score > best_score:
                best_score = score
                best_grid = (vl, hl, cw)

        if best_grid:
            vl, hl, cw = best_grid
            # Only validate intersections when supplementing existing grids
            # (not when border rect is the sole detection method, as faint
            # lines would be incorrectly removed)
            if grids_found:
                vl, hl = validate_intersections(
                    pixels, vl, hl, W, H, thresh=200, min_ratio=0.2)
            # Trim border-edge cells if much narrower than average
            # (border rect may extend beyond actual grid)
            for _lines, _label in [(vl, 'v'), (hl, 'h')]:
                if len(_lines) < 4:
                    continue
                gaps = [_lines[i+1] - _lines[i] for i in range(len(_lines)-1)]
                median_gap = sorted(gaps)[len(gaps)//2]
                while len(_lines) > 3 and (
                        _lines[1] - _lines[0]) < median_gap * 0.75:
                    _lines.pop(0)
                while len(_lines) > 3 and (
                        _lines[-1] - _lines[-2]) < median_gap * 0.75:
                    _lines.pop()
            if len(vl) >= 3 and len(hl) >= 3:
                grids_found.append({
                    'v_lines': vl,
                    'h_lines': hl,
                    'rows': len(hl) - 1,
                    'cols': len(vl) - 1,
                    'v_phase': vl[0] % cw if cw > 0 else 0,
                    '_priority': 2,  # Border rect: lowest priority
                })

    # Filter out tiny grids (< 4x4)
    grids_found = [g for g in grids_found
                   if g['rows'] >= 4 and g['cols'] >= 4]

    # Deduplicate overlapping grids
    # Sort by: priority first (lower=better), then by size (larger=better)
    grids_found.sort(key=lambda g: (g.get('_priority', 9), -(g['rows'] * g['cols'])))
    final_grids = []
    for g in grids_found:
        overlaps = False
        for fg in final_grids:
            g_x1, g_y1 = g['v_lines'][0], g['h_lines'][0]
            g_x2, g_y2 = g['v_lines'][-1], g['h_lines'][-1]
            f_x1, f_y1 = fg['v_lines'][0], fg['h_lines'][0]
            f_x2, f_y2 = fg['v_lines'][-1], fg['h_lines'][-1]

            overlap_x = max(0, min(g_x2, f_x2) - max(g_x1, f_x1))
            overlap_y = max(0, min(g_y2, f_y2) - max(g_y1, f_y1))
            g_area = (g_x2 - g_x1) * (g_y2 - g_y1)
            if g_area > 0 and (overlap_x * overlap_y) / g_area > 0.3:
                overlaps = True
                break
        if not overlaps:
            final_grids.append(g)

    # Trim shared boundary lines between adjacent grids
    # When two grids share a boundary H-line, remove it from one grid.
    # Prefer trimming from: lower-priority grid, or if equal, the one
    # where the shared line is the bottom edge (trim its last h_line).
    trimmed = set()
    for i, g in enumerate(final_grids):
        for j, other in enumerate(final_grids):
            if i == j:
                continue
            pair = (min(i, j), max(i, j))
            if pair in trimmed:
                continue
            g_pri = g.get('_priority', 9)
            o_pri = other.get('_priority', 9)
            # Check if g's last H-line == other's first H-line
            if g['h_lines'][-1] == other['h_lines'][0]:
                # Trim from g (upper grid's bottom edge) unless g has
                # higher priority and other has lower priority
                if g_pri < o_pri and len(other['h_lines']) > 3:
                    other['h_lines'] = other['h_lines'][1:]
                    other['rows'] = len(other['h_lines']) - 1
                elif len(g['h_lines']) > 3:
                    g['h_lines'] = g['h_lines'][:-1]
                    g['rows'] = len(g['h_lines']) - 1
                trimmed.add(pair)
            # Check if g's first H-line == other's last H-line
            # (other is above g; trim from other's bottom edge)
            elif g['h_lines'][0] == other['h_lines'][-1]:
                if o_pri < g_pri and len(g['h_lines']) > 3:
                    g['h_lines'] = g['h_lines'][1:]
                    g['rows'] = len(g['h_lines']) - 1
                elif len(other['h_lines']) > 3:
                    other['h_lines'] = other['h_lines'][:-1]
                    other['rows'] = len(other['h_lines']) - 1
                trimmed.add(pair)

    # Step 4: Build output for each grid
    results = []

    debug = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(debug)
    colors = [(255, 0, 0), (0, 0, 255), (0, 180, 0), (200, 0, 200)]

    for idx, grid in enumerate(final_grids):
        vg = grid['v_lines']
        hg = grid['h_lines']
        rows = grid['rows']
        cols = grid['cols']

        grid_dir = os.path.join(output_dir, f'grid{idx}')
        os.makedirs(grid_dir, exist_ok=True)

        crude_map = []
        for r in range(rows):
            row_data = []
            for c in range(cols):
                x1, y1 = vg[c], hg[r]
                x2, y2 = vg[c + 1], hg[r + 1]
                row_data.append(classify_cell_basic(pixels, x1, y1, x2, y2))
            crude_map.append(row_data)

        # Content filter: skip grids where most cells have content (text area)
        non_empty = sum(1 for row in crude_map for c in row if c != '.')
        content_ratio = non_empty / (rows * cols) if rows * cols > 0 else 1
        if content_ratio > 0.55:
            continue  # Too much content — likely text, not puzzle grid

        # Width filter: grids spanning >80% of page width with high content are junk
        grid_width = vg[-1] - vg[0]
        if grid_width > W * 0.80 and content_ratio > 0.40:
            continue  # Full-width grid with significant content — likely header/text

        tile_dir = os.path.join(grid_dir, 'tiles')
        os.makedirs(tile_dir, exist_ok=True)
        for r in range(rows):
            for c in range(cols):
                x1, y1 = vg[c], hg[r]
                x2, y2 = vg[c + 1], hg[r + 1]
                img.crop((x1, y1, x2, y2)).save(
                    os.path.join(tile_dir, f'r{r:02d}_c{c:02d}.png'))

        cw = max(vg[c + 1] - vg[c] for c in range(cols))
        ch = max(hg[r + 1] - hg[r] for r in range(rows))
        scale = 2
        pad_x, pad_y = 4, 16
        comp_w = cols * (cw * scale + pad_x) + pad_x
        comp_h = rows * (ch * scale + pad_y) + pad_y
        composite = Image.new('L', (comp_w, comp_h), 255)
        draw_c = ImageDraw.Draw(composite)

        for r in range(rows):
            for c in range(cols):
                x1, y1 = vg[c], hg[r]
                x2, y2 = vg[c + 1], hg[r + 1]
                cell_img = img.crop((x1, y1, x2, y2)).resize(
                    (cw * scale, ch * scale), Image.NEAREST)
                cx = c * (cw * scale + pad_x) + pad_x
                cy = r * (ch * scale + pad_y) + pad_y
                composite.paste(cell_img, (cx, cy))
                draw_c.text((cx, cy - 12), f"{r},{c}", fill=0)

        composite_path = os.path.join(grid_dir, 'composite.png')
        composite.save(composite_path)

        color = colors[idx % len(colors)]
        for y in hg:
            draw.line([(vg[0] - 5, y), (vg[-1] + 5, y)], fill=color, width=2)
        for x in vg:
            draw.line([(x, hg[0] - 5), (x, hg[-1] + 5)], fill=color, width=2)
        draw.text((vg[0], hg[0] - 15),
                  f"Grid {idx}: {rows}x{cols}", fill=color)

        # Compute actual cell sizes from detected grid lines
        actual_cw = round((vg[-1] - vg[0]) / cols) if cols > 0 else 0
        actual_ch = round((hg[-1] - hg[0]) / rows) if rows > 0 else 0
        results.append({
            'cell_w': actual_cw,
            'cell_h': actual_ch,
            'h_lines': hg,
            'v_lines': vg,
            'rows': rows,
            'cols': cols,
            'crude_map': crude_map,
            'composite_path': composite_path,
            'tile_dir': tile_dir,
            'img_path': img_path,
            'grid_index': idx,
        })

    overlay_path = os.path.join(output_dir, 'overlay.png')
    debug.save(overlay_path)
    for r in results:
        r['overlay_path'] = overlay_path

    return results


def _split_by_gaps(lines, cell_size, max_gap_cells=2):
    """Split line list into groups separated by large gaps."""
    if len(lines) < 2:
        return [lines]
    groups = [[lines[0]]]
    for i in range(1, len(lines)):
        if lines[i] - lines[i - 1] > cell_size * max_gap_cells:
            groups.append([lines[i]])
        else:
            groups[-1].append(lines[i])
    return groups


def _split_by_content(h_lines, cell_h, pixels, W, H, v_start, v_end, thresh=220):
    """Split H-lines where there's an empty band between consecutive lines.

    This catches stacked puzzles where the gap is barely more than 1 cell
    but the inter-line region has near-zero content.
    """
    if len(h_lines) < 4:
        return [h_lines]

    groups = [[h_lines[0]]]
    for i in range(1, len(h_lines)):
        gap = h_lines[i] - h_lines[i - 1]

        # Only check gaps slightly larger than 1 cell
        if gap > cell_h * 1.03:
            margin = 4
            y_start = h_lines[i - 1] + margin
            y_end = h_lines[i] - margin
            if y_end > y_start:
                total = (y_end - y_start) * max(1, v_end - v_start)
                dark = 0
                for y in range(y_start, y_end):
                    for x in range(max(0, v_start), min(W, v_end)):
                        if pixels[x, y] < thresh:
                            dark += 1
                density = dark / total if total > 0 else 1
                if density < 0.01:
                    # Empty band — puzzle boundary
                    groups.append([h_lines[i]])
                    continue

        groups[-1].append(h_lines[i])
    return groups


def _find_border_rect(pixels, W, H, thresh=180, min_length_ratio=0.3):
    """Find large rectangular borders in the image (for faint-line puzzles).

    Returns list of (x1, y1, x2, y2) rectangles.
    """
    # Scan for strong horizontal lines
    h_lines = []
    for y in range(int(H * 0.15), H - 10):
        dark = 0
        run_start = None
        max_run = 0
        run_s = 0
        run_e = 0
        for x in range(0, W):
            if pixels[x, y] < thresh:
                if run_start is None:
                    run_start = x
                dark += 1
            else:
                if run_start is not None:
                    run_len = x - run_start
                    if run_len > max_run:
                        max_run = run_len
                        run_s = run_start
                        run_e = x
                    run_start = None
        if run_start is not None:
            run_len = W - run_start
            if run_len > max_run:
                max_run = run_len
                run_s = run_start
                run_e = W
        if max_run > W * min_length_ratio:
            h_lines.append((y, run_s, run_e, max_run))

    # Cluster nearby H-lines (within 3px)
    h_clusters = []
    for line in h_lines:
        if h_clusters and line[0] - h_clusters[-1][-1][0] <= 3:
            h_clusters[-1].append(line)
        else:
            h_clusters.append([line])

    # Keep the strongest line from each cluster
    strong_h = []
    for cluster in h_clusters:
        best = max(cluster, key=lambda l: l[3])
        strong_h.append(best)

    # Look for pairs of H-lines that could be top/bottom of a rectangle
    rects = []
    for i in range(len(strong_h)):
        for j in range(i + 1, len(strong_h)):
            y1 = strong_h[i][0]
            y2 = strong_h[j][0]
            height = y2 - y1
            if height < 100 or height > H * 0.8:
                continue
            # Check for matching vertical lines on left and right
            x_left = max(strong_h[i][1], strong_h[j][1])
            x_right = min(strong_h[i][2], strong_h[j][2])
            if x_right - x_left < W * 0.2:
                continue

            # Verify left vertical line
            left_dark = sum(1 for y in range(y1, y2) if pixels[x_left, y] < thresh)
            right_dark = sum(1 for y in range(y1, y2)
                             if x_right - 1 < W and pixels[x_right - 1, y] < thresh)
            v_span = y2 - y1
            if left_dark > v_span * 0.5 or right_dark > v_span * 0.5:
                rects.append((x_left, y1, x_right, y2))

    # Deduplicate: keep largest non-overlapping rectangles
    rects.sort(key=lambda r: -(r[2] - r[0]) * (r[3] - r[1]))
    final = []
    for r in rects:
        overlaps = False
        for f in final:
            ox = max(0, min(r[2], f[2]) - max(r[0], f[0]))
            oy = max(0, min(r[3], f[3]) - max(r[1], f[1]))
            area_r = (r[2] - r[0]) * (r[3] - r[1])
            if area_r > 0 and (ox * oy) / area_r > 0.3:
                overlaps = True
                break
        if not overlaps:
            final.append(r)
    return final


def detect_grid(img_path, output_dir):
    """Legacy interface: returns the first (largest) grid found, or None."""
    grids = detect_grids(img_path, output_dir)
    if not grids:
        return None
    return grids[0]


def crude_map_to_text(crude_map):
    """Convert crude map to readable text string."""
    lines = []
    cols = len(crude_map[0]) if crude_map else 0
    hdr = "     " + "".join(f"{c:>3}" for c in range(cols))
    lines.append(hdr)
    for r, row in enumerate(crude_map):
        line = f"  {r:2d}: " + "".join(f"  {c}" for c in row)
        lines.append(line)
    return "\n".join(lines)


if __name__ == '__main__':
    import sys
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'fullpage_p5.png'
    name = os.path.basename(img_path).replace('.png', '')
    grids = detect_grids(img_path, f'output/{name}')
    if grids:
        for g in grids:
            print(f"\nGrid {g['grid_index']}: {g['rows']}x{g['cols']}, "
                  f"cell={g['cell_w']}x{g['cell_h']}")
            print(f"  V: {g['v_lines']}")
            print(f"  H: {g['h_lines']}")
            print(crude_map_to_text(g['crude_map']))
    else:
        print("No grids detected")
