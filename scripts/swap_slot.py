#!/usr/bin/env python3
"""
Instant single-cell swap utility for gradient-moments skill.
Swaps a chosen cell (by --tile 1..9 --cell 1..N or --slot 0..80) with one of its Top backup candidates
(--backup 1..6) or an explicit photo --pk, pulls the replacement original if needed, and re-renders tiles in ~2 seconds.
"""
import argparse
import json
from pathlib import Path

from match_and_render import fetch_originals, render_all_outputs


def main():
    ap = argparse.ArgumentParser(description="Swap a single cell in a rendered gradient Moments grid and re-render.")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, help="Tile number 1..9")
    ap.add_argument("--cell", type=int, help="Cell number inside tile (1..9 for 9x9)")
    ap.add_argument("--slot", type=int, default=-1, help="Direct slot index (alternative to --tile/--cell)")
    ap.add_argument("--backup", type=int, default=1, help="1-indexed backup candidate number to swap in")
    ap.add_argument("--pk", type=int, default=-1, help="Explicit photo pk to swap in (overrides --backup)")
    ap.add_argument("--harmonize", type=float, default=0.30)
    args = ap.parse_args()

    work_dir = Path(args.work).resolve()
    pipe_dir = work_dir / ".cache" / "pipeline"
    out_dir = Path(args.out).resolve()

    manifest = json.loads((pipe_dir / "stage05_final_manifest.json").read_text())
    pool_by_pk = {x["pk"]: x for x in json.loads((pipe_dir / "stage04_enriched_pool.json").read_text())}
    slots = manifest["slots"]
    grid = manifest["grid"]

    target_slot = None
    for s in slots:
        if args.slot >= 0 and s["slot"] == args.slot:
            target_slot = s
            break
        if args.tile and args.cell and s["tile"] == args.tile and s["cell"] == args.cell:
            target_slot = s
            break
    if target_slot is None:
        raise SystemExit("Slot not found. Pass --tile <1..9> --cell <1..k> or --slot <idx>.")

    used_pks = {s["photo"]["pk"] for s in slots}
    if args.pk >= 0:
        new_pk = args.pk
    else:
        bks = [b for b in target_slot["backups"] if b["pk"] not in used_pks]
        if args.backup < 1 or args.backup > len(bks):
            raise SystemExit(f"Invalid --backup {args.backup}; available unused backups: {len(bks)}")
        new_pk = bks[args.backup - 1]["pk"]

    if new_pk not in pool_by_pk:
        raise SystemExit(f"pk={new_pk} not found in stage04_enriched_pool.json")

    old_photo = target_slot["photo"]
    new_photo = pool_by_pk[new_pk]
    target_slot["photo"] = new_photo
    print(f"Swapping tile {target_slot['tile']} cell {target_slot['cell']} (slot {target_slot['slot']}): {old_photo['filename']} (pk={old_photo['pk']}) -> {new_photo['filename']} (pk={new_pk})")

    orig_map = fetch_originals([s["photo"] for s in slots], work_dir)
    render_all_outputs(manifest, orig_map, work_dir, out_dir, grid=grid, harmonize_strength=args.harmonize)
    (pipe_dir / "stage05_final_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print("Swap & re-render complete!")


if __name__ == "__main__":
    main()
