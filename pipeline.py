#!/usr/bin/env python3
"""
Puzzle extraction pipeline:
1. Detect grid structures in page image (PIL) — multiple grids per page
2. Send each grid's composite + original to Gemini for cell classification
3. Assemble ASCII representation
"""
import os
import sys
import json
import base64
import time
import re
import requests
from grid_detect import detect_grids, crude_map_to_text

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def image_to_base64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


def call_gemini(prompt, image_paths, temperature=0.1):
    """Call Gemini API with text prompt and images."""
    parts = []

    for img_path in image_paths:
        b64 = image_to_base64(img_path)
        ext = os.path.splitext(img_path)[1].lower()
        mime = {'png': 'image/png', 'jpg': 'image/jpeg', 'jpeg': 'image/jpeg'}.get(ext.lstrip('.'), 'image/png')
        parts.append({
            "inlineData": {"mimeType": mime, "data": b64}
        })

    parts.append({"text": prompt})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 16384,
            "responseMimeType": "application/json",
        }
    }

    resp = requests.post(
        f"{GEMINI_URL}?key={GEMINI_API_KEY}",
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )

    if resp.status_code != 200:
        print(f"  Gemini API error {resp.status_code}: {resp.text[:500]}")
        return None

    data = resp.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        print(f"  Failed to parse Gemini response: {e}")
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            print(f"  Raw response (first 500 chars): {text[:500]}")
            # Fix common Gemini JSON issues: trailing commas
            fixed = re.sub(r',\s*([}\]])', r'\1', text)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                pass
            # Try to find JSON in the text
            start = text.find('{')
            end = text.rfind('}') + 1
            if start >= 0 and end > start:
                fixed = re.sub(r',\s*([}\]])', r'\1', text[start:end])
                return json.loads(fixed)
        except Exception as e2:
            print(f"  Also failed with fix: {e2}")
        return None


CLASSIFY_PROMPT_TEMPLATE = """You are analyzing a puzzle grid from the WPF Puzzle Grand Prix 2024 competition.

I'm showing you two images:
1. The ORIGINAL page image (for context — see puzzle type, rules, layout)
2. A COMPOSITE image showing ONE detected grid region, tiled into cells. Each cell is labeled with "row,col" coordinates (0-indexed). The cells are upscaled 2x for readability.

This grid region has <<ROWS>> rows and <<COLS>> columns, each cell approximately <<CELL_W>>x<<CELL_H>> pixels in the original.

The grid region starts at pixel position (<<X_MIN>>, <<Y_MIN>>) in the original image.

Here is a crude pixel-density map ('.'=>white/empty, '*'=>has dark content, '#'=>grey-filled):

<<CRUDE_MAP>>

YOUR TASK:
Classify what this grid region contains. It might be:
- A main puzzle grid
- An example/solution grid
- A combination (clue area + puzzle cells)

For the puzzle grid(s) in this region, provide:
1. name: puzzle name and number (e.g. "8. Yajilin")
2. type: puzzle type
3. grid_bounds: top_row, left_col, bottom_row, right_col (inclusive, 0-indexed within THIS grid region)
4. cells: dict mapping "R,C" (relative to grid_bounds) to cell content. ONLY non-empty cells.

Cell content codes:
- "empty" — explicitly empty
- "N" — a number (e.g. "3", "12")
- "grey" — solid grey cell
- "grey_arrow:DIR:N" — grey cell with arrow (up/down/left/right) and number N
- "black" — solid black cell
- "letter:X" — contains letter X
- "water" — water/wave symbol
- "ship:TYPE" — ship piece (sub/top/bottom/left/right/mid)
- "diamond:N,S,E,W" — diamond compass clue (- for blank)
- "dot" — small dot marker
- "x" — X mark
- "circle" — circle marker
- "square" — square marker
- "arrow:DIR" — arrow pointing up/down/left/right
- "clue:N" — number that's a clue outside the playable grid
- "other:description" — anything else

Also identify:
- row_clues: dict mapping row index to list of clue values
- col_clues: dict mapping col index to list of clue values
- answer_row_numbers: list of answer numbers along top of grid (if present)

Return JSON:
- "description": what this grid region contains
- "puzzles": array of puzzle objects, each with:
  - "name", "type", "grid_bounds" (top, left, bottom, right),
  - "grid_size" (rows, cols), "cells", "row_clues", "col_clues",
  - "answer_row_numbers", "notes"

Be precise. Double-check arrow directions and numbers. Unlisted cells within bounds are empty.
"""


def classify_grid(grid_result):
    """Send one grid's composite + original to Gemini for classification."""
    prompt = CLASSIFY_PROMPT_TEMPLATE \
        .replace('<<ROWS>>', str(grid_result['rows'])) \
        .replace('<<COLS>>', str(grid_result['cols'])) \
        .replace('<<CELL_W>>', str(grid_result['cell_w'])) \
        .replace('<<CELL_H>>', str(grid_result['cell_h'])) \
        .replace('<<X_MIN>>', str(grid_result['v_lines'][0])) \
        .replace('<<Y_MIN>>', str(grid_result['h_lines'][0])) \
        .replace('<<CRUDE_MAP>>', crude_map_to_text(grid_result['crude_map']))

    images = [grid_result['img_path'], grid_result['composite_path']]
    print(f"  Calling Gemini ({GEMINI_MODEL}) with {len(images)} images...")
    start = time.time()
    result = call_gemini(prompt, images)
    elapsed = time.time() - start
    print(f"  Gemini responded in {elapsed:.1f}s")
    return result


def format_ascii(puzzle, grid_result):
    """Convert a classified puzzle to ASCII text."""
    bounds = puzzle.get('grid_bounds', {})
    if isinstance(bounds, list):
        top, left, bottom, right = bounds[0], bounds[1], bounds[2], bounds[3]
    elif isinstance(bounds, dict):
        top = bounds.get('top', bounds.get('top_row', 0))
        left = bounds.get('left', bounds.get('left_col', 0))
        bottom = bounds.get('bottom', bounds.get('bottom_row', 0))
        right = bounds.get('right', bounds.get('right_col', 0))
    else:
        top, left, bottom, right = 0, 0, 0, 0
    grid_rows = bottom - top + 1
    grid_cols = right - left + 1

    cells = puzzle.get('cells', {})
    puzzle_type = puzzle.get('type', '').lower()

    grid = [['.' for _ in range(grid_cols)] for _ in range(grid_rows)]

    for key, value in cells.items():
        try:
            r, c = map(int, key.split(','))
            # Check absolute coords (within grid_bounds), then relative
            if top <= r <= bottom and left <= c <= right:
                gr, gc = r - top, c - left
            elif 0 <= r < grid_rows and 0 <= c < grid_cols:
                gr, gc = r, c
            else:
                continue
            if 0 <= gr < grid_rows and 0 <= gc < grid_cols:
                grid[gr][gc] = format_cell(value, puzzle_type)
        except (ValueError, IndexError):
            continue

    max_width = max(max(len(cell) for cell in row) for row in grid) if grid else 1
    max_width = max(max_width, 3)

    lines = []
    lines.append(f"{'=' * 60}")
    lines.append(f"{puzzle.get('name', 'Unknown')} [{puzzle.get('type', '?')}]")
    if puzzle.get('notes'):
        lines.append(f"Notes: {puzzle['notes']}")
    lines.append(f"Grid: {grid_rows}x{grid_cols}")
    lines.append("")

    col_clues = puzzle.get('col_clues', {})
    if col_clues:
        max_depth = max(len(v) for v in col_clues.values()) if col_clues else 0
        for depth in range(max_depth):
            row_str = " " * 6
            for gc in range(grid_cols):
                clues = col_clues.get(str(gc), [])
                val = clues[depth] if depth < len(clues) else ""
                row_str += f"{val:>{max_width}} "
            lines.append(row_str)
        lines.append("")

    answer_nums = puzzle.get('answer_row_numbers', [])
    if answer_nums:
        row_str = " " * 6
        for num in answer_nums:
            row_str += f"{num:>{max_width}} "
        lines.append(f"  Ans:{row_str.rstrip()}")

    row_clues = puzzle.get('row_clues', {})
    for gr in range(grid_rows):
        clue = row_clues.get(str(gr), [])
        clue_str = ",".join(str(c) for c in clue) if clue else ""
        row_str = f"{clue_str:>5} "
        for gc in range(grid_cols):
            row_str += f"{grid[gr][gc]:>{max_width}} "
        lines.append(row_str)

    lines.append("")
    return "\n".join(lines)


def format_cell(value, puzzle_type=""):
    """Format a single cell value for ASCII display."""
    if not value or value == "empty":
        return "."
    if value == "grey":
        return "###"
    if value == "black":
        return "XXX"
    if value == "water":
        return "~~~"
    if value == "dot":
        return " o "
    if value == "x":
        return " x "
    if value == "circle":
        return " O "
    if value == "square":
        return "[#]"

    if value.startswith("grey_arrow:"):
        parts = value.split(":")
        if len(parts) >= 3:
            direction = parts[1][0].upper()
            arrow_map = {'U': '↑', 'D': '↓', 'L': '←', 'R': '→'}
            arrow = arrow_map.get(direction, '?')
            num = parts[2]
            return f"{arrow}{num}"
        return value

    if value.startswith("letter:"):
        return f" {value[7:]} "

    if value.startswith("clue:"):
        return value[5:]

    if value.startswith("diamond:"):
        return value[8:]

    if value.startswith("ship:"):
        ship_map = {'sub': 'O', 'top': '^', 'bottom': 'v', 'left': '<', 'right': '>', 'mid': '#'}
        return ship_map.get(value[5:], value[5:])

    if value.startswith("arrow:"):
        arrow_map = {'up': '↑', 'down': '↓', 'left': '←', 'right': '→'}
        return arrow_map.get(value[6:], '?')

    if value.startswith("N:"):
        return f" {value[2:]} "

    if value.startswith("other:"):
        return value[6:][:3]

    # Plain number
    try:
        int(value)
        return f" {value} "
    except ValueError:
        pass

    return value[:3]


def process_page(img_path, output_dir):
    """Full pipeline for one page — detects and processes all grids."""
    name = os.path.basename(img_path).replace('.png', '')
    page_out = os.path.join(output_dir, name)
    os.makedirs(page_out, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Processing: {name}")
    print(f"{'=' * 60}")

    # Step 1: Detect all grids
    print("Step 1: Detecting grids...")
    grids = detect_grids(img_path, page_out)
    if not grids:
        print("  WARNING: No grids detected!")
        return None

    print(f"  Found {len(grids)} grid(s):")
    for g in grids:
        print(f"    Grid {g['grid_index']}: {g['rows']}x{g['cols']}, "
              f"cell={g['cell_w']}x{g['cell_h']}")

    # Step 2: Classify each grid with Gemini
    all_puzzles = []
    all_ascii = [f"Page: {name}", f"Source: {img_path}", ""]

    for grid in grids:
        grid_idx = grid['grid_index']
        print(f"\nStep 2.{grid_idx}: Classifying Grid {grid_idx} "
              f"({grid['rows']}x{grid['cols']})...")

        classification = classify_grid(grid)
        if not classification:
            print(f"  ERROR: Gemini classification failed for Grid {grid_idx}!")
            continue

        # Save per-grid classification
        grid_dir = os.path.join(page_out, f'grid{grid_idx}')
        os.makedirs(grid_dir, exist_ok=True)
        json_path = os.path.join(grid_dir, 'classification.json')
        with open(json_path, 'w') as f:
            json.dump(classification, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {json_path}")

        # Step 3: Format ASCII for each puzzle in this grid
        puzzles = classification.get('puzzles', [])
        for puzzle in puzzles:
            ascii_text = format_ascii(puzzle, grid)
            all_ascii.append(ascii_text)
            all_puzzles.append(puzzle)
            print(f"  Puzzle: {puzzle.get('name', '?')} ({puzzle.get('type', '?')})")

        # Delay between API calls
        if grid != grids[-1]:
            time.sleep(1)

    full_text = "\n".join(all_ascii)

    # Save combined ASCII output
    txt_path = os.path.join(page_out, 'puzzles.txt')
    with open(txt_path, 'w') as f:
        f.write(full_text)
    print(f"\n  Saved ASCII: {txt_path}")

    return {
        'name': name,
        'grids': grids,
        'puzzles': all_puzzles,
        'ascii': full_text,
        'txt_path': txt_path,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='WPF Puzzle extraction pipeline')
    parser.add_argument('pages', nargs='*', help='Page image files to process')
    parser.add_argument('--brain', action='store_true',
                        help='Use Claude Opus brain for puzzle-specific prompts + validation')
    parser.add_argument('--no-validate', action='store_true',
                        help='Skip Claude validation step (only with --brain)')
    parser.add_argument('--solutions', action='store_true',
                        help='Process solution pages (fullpage_s*.png)')

    args = parser.parse_args()

    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)

    # Solution page processing
    if args.solutions:
        from solution_extract import process_solution_page
        sol_pages = args.pages or sorted([
            f for f in os.listdir('.')
            if f.startswith('fullpage_s') and f.endswith('.png')
            and '_' not in f[10:]
        ])
        print(f"Processing {len(sol_pages)} solution pages: {sol_pages}")
        for page in sol_pages:
            if not os.path.exists(page):
                print(f"  WARNING: {page} not found")
                continue
            process_solution_page(page, output_dir)
        return

    # Brain-enhanced pipeline
    if args.brain:
        from puzzle_brain import process_page_with_brain
        pages = args.pages or sorted([
            f for f in os.listdir('.')
            if f.startswith('fullpage_p') and f.endswith('.png')
            and '_' not in f[10:]
        ])
        print(f"Brain mode: processing {len(pages)} pages: {pages}")
        results = []
        for page in pages:
            if not os.path.exists(page):
                print(f"  WARNING: {page} not found")
                continue
            try:
                result = process_page_with_brain(
                    page, output_dir, validate=not args.no_validate)
                if result:
                    results.append(result)
            except Exception as e:
                print(f"  ERROR processing {page}: {e}")
                import traceback
                traceback.print_exc()
            if page != pages[-1]:
                time.sleep(1)

        print(f"\n{'=' * 60}")
        print(f"Brain mode done! Processed {len(results)}/{len(pages)} pages.")
        for r in results:
            grids_str = ", ".join(f"{g['rows']}x{g['cols']}" for g in r['grids'])
            print(f"  {r['name']}: {r['txt_path']} (grids: {grids_str})")
        return

    # Original generic pipeline
    if args.pages:
        pages = args.pages
    else:
        pages = sorted(
            [f for f in os.listdir('.') if f.startswith('fullpage_p') and f.endswith('.png') and '_' not in f[10:]],
        )
        if not pages:
            pages = sorted([f for f in os.listdir('.') if f.startswith('fullpage_p') and f.endswith('.png')])

    print(f"Will process {len(pages)} pages: {pages}")

    results = []
    for page in pages:
        try:
            result = process_page(page, output_dir)
            if result:
                results.append(result)
                print(f"\n  === OUTPUT for {page} ===")
                print(result['ascii'])
        except Exception as e:
            print(f"  ERROR processing {page}: {e}")
            import traceback
            traceback.print_exc()

        if page != pages[-1]:
            time.sleep(1)

    print(f"\n{'=' * 60}")
    print(f"Done! Processed {len(results)}/{len(pages)} pages.")
    print(f"Output directory: {output_dir}/")
    for r in results:
        grids_str = ", ".join(f"{g['rows']}x{g['cols']}" for g in r['grids'])
        print(f"  {r['name']}: {r['txt_path']} (grids: {grids_str})")


if __name__ == '__main__':
    main()
