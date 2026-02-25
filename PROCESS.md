# WPF Puzzle Grand Prix 2024 — Grid Extraction Process

## Goal

Convert 13 scanned page images from the WPF Puzzle Grand Prix 2024 competition booklet
into machine-readable ASCII puzzle representations — grid contents, clue numbers, arrows,
special cell types, etc.

## Input

13 PNG page scans (`fullpage_p1.png` through `fullpage_p13.png`), each ~620x876 pixels,
containing 1-2 puzzle grids plus instructions and examples.

## Pipeline

```
fullpage_pN.png → grid_detect.py → composite tiles → pipeline.py (Gemini 2.5 Flash) → puzzles.txt
```

### Step 1: Grid Detection (`grid_detect.py`)

Pure PIL-based (no OpenCV, no ML). Detects grid structures through:

1. **Autocorrelation** on row/column darkness profiles to find periodic grid line spacing
2. **Phase-based alignment** — scores every offset (0..cell_size-1) to find where grid lines
   best align with dark pixels
3. **Multi-candidate cell sizes** — when cell_w/cell_h ratio > 1.5, tries both square options
4. **Main pass** — finds grid lines with strict continuous dark run requirements (25% of span)
5. **Fallback pass** — relaxed parameters, limited V-scan range, ghost line filtering
6. **Border rectangle detection** — for puzzles with faint/dotted internal lines but solid borders
   (e.g. Shikaku on p2, Pentominous on p12, Sashigane on p13)
7. **Content-based splitting** — detects empty bands between stacked puzzles on the same page
8. **Priority-based dedup** — main pass > fallback > border rect; prevents overlapping grids
9. **Shared boundary trimming** — removes duplicate grid lines where adjacent puzzles share edges

Output per grid: overlay image, composite tile image (cells upscaled 2x with row,col labels),
crude pixel-density map, individual cell tile PNGs.

### Step 2: Gemini Classification (`pipeline.py`)

Each grid's composite + original page image sent to Gemini 2.5 Flash with a detailed prompt:
- Identifies puzzle type and number
- Classifies each cell (empty, number, grey, arrow, letter, ship, diamond, dot, etc.)
- Extracts row/column clues, answer row numbers, notes
- Returns structured JSON

### Step 3: ASCII Formatting

JSON → human-readable ASCII with Unicode arrows (←→↑↓), water (~~~), ships, etc.

## Challenges Solved

### Multiple grids per page
Pages 2-10 each contain two puzzle grids. The pipeline detects and processes them independently.
Key technique: content-based H-line splitting detects empty bands between stacked puzzles.

### Stacked puzzles sharing boundary lines (p10)
The two Compass puzzles share y=493 as a boundary. `try_extend_grid()` would add it to both.
Solved with shared boundary trimming that removes the duplicate from the upper grid.

### Faint/dotted grid lines (p2 Shikaku, p12, p13)
Some puzzles use dotted or very light internal lines. Main pass and fallback both fail.
Solved with border rectangle detection — finds solid rectangular borders, then subdivides
using autocorrelation or existing grid cell sizes as candidates.

### False positives from text areas
Text lines on pages create horizontal dark bands that look like grid lines.
Solved with: limited V-scan range (skip left 25%), ghost line filtering (minimum dark run),
content ratio filter (skip grids where >55% cells have content).

### Wrong cell size selection (p2 Shikaku)
The 6x11 Shikaku grid has cell_w≈26px, but autocorrelation returns 23 and the other grid on
the page has 37px cells. The match_bonus in scoring biases toward 37px → 6x7 instead of 6x11.
**Still an open issue.** The border rect captures the right area; Gemini can see the finer grid.

### Regressions from fallback pass (p4, p5, p6)
The fallback's relaxed parameters found V-lines in text areas, creating larger grids that won
dedup over correct main-pass results. Solved with priority-based dedup (main=0, fallback=1,
border_rect=2) — higher priority grids always win over lower when they overlap.

## Results

| Page | Grids Detected | Puzzles | Status |
|------|---------------|---------|--------|
| p1 | 10x10 | 1. Battleships | OK |
| p2 | 6x6 + 6x7 | 2. Easy As, 3. Shikaku | Shikaku should be 6x11 |
| p3 | 6x6 + 4x4 | 4-5. Skyscrapers | Grid 1 Gemini misread |
| p4 | 10x10 + 9x9 | 6-7. Tapa (Island Sizes) | OK |
| p5 | 10x10 + 8x8 | 8-9. Yajilin | OK |
| p6 | 10x10 + 10x10 | 10. Dominion, 11. Gaps | OK |
| p7 | 11x14 + 4x5 | 12. Meandering Words, 13. Scrabble | OK |
| p8 | 10x10 + 8x8 | 14. Ripple Effect (two grids) | OK |
| p9 | 9x9 + 8x8 | 16-17. Sudoku (Unmarked Thermo) | Gemini thermo artifacts |
| p10 | 10x10 + 9x9 | 18-19. Compass | OK |
| p11 | 10x10 | 20. Fillomino (Galaxies) | OK |
| p12 | 10x10 | 21. Pentominous | OK |
| p13 | 10x10 | 22. Sashigane | OK |

**22 puzzles extracted, 10/13 pages fully correct, 3 with minor issues.**

## Tech Stack

- Python 3, PIL/Pillow (grid detection)
- Gemini 2.5 Flash API (cell classification)
- No OpenCV, no ML training — pure algorithmic grid detection

## Running

```bash
# Full pipeline (all 13 pages)
python3 pipeline.py

# Single page
python3 pipeline.py fullpage_p5.png

# Grid detection only (no Gemini)
python3 -c "import grid_detect; grid_detect.detect_grids('fullpage_p5.png', 'output/fullpage_p5')"
```
