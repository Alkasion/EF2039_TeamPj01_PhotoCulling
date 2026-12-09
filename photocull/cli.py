"""Command-line entry point: ``python -m photocull <command> <folder>``.

Commands
--------
dedup    group duplicate / near-duplicate photos and recommend the best shot
faces    cluster photos by the people who appear in them
all      run every step above

Feature modules are imported lazily inside each command so that a missing
optional dependency (for example the face model) only affects its own command.
"""

import argparse
from pathlib import Path

from photocull import __version__, report
from photocull.io_utils import move_to_review, scan_images


def run_dedup(photo_paths: list[Path], args: argparse.Namespace) -> dict:
    """Run duplicate grouping and optionally move redundant shots to review."""
    from photocull.duplicates.pipeline import find_duplicate_groups

    groups = find_duplicate_groups(
        photo_paths,
        hash_threshold=args.hash_threshold,
        similarity_threshold=args.similarity_threshold,
        use_embeddings=not args.hash_only,
    )
    print(f"[dedup] {len(groups)} duplicate group(s) found")
    for group in groups:
        print(f"  group {group.group_id} ({group.kind}): keep {group.best.name}, "
              f"{len(group.redundant)} redundant")

    # Only move files when the user explicitly asks for it; nothing is deleted.
    if args.apply:
        for group in groups:
            for redundant_path in group.redundant:
                move_to_review(redundant_path, Path(args.review_dir) / "duplicates")
        print(f"[dedup] redundant photos moved to {args.review_dir}/duplicates")

    return {"duplicates": report.duplicates_to_dict(groups)}


def run_faces(photo_paths: list[Path], args: argparse.Namespace) -> dict:
    """Run face clustering and print one line per person."""
    from photocull.faces.pipeline import cluster_faces

    clusters = cluster_faces(photo_paths)
    print(f"[faces] {len(clusters)} person cluster(s) found")
    for cluster in clusters:
        label = "unclustered" if cluster.person_id < 0 else f"person {cluster.person_id}"
        print(f"  {label}: {len(cluster.faces)} face(s) in {len(cluster.photos)} photo(s)")

    return {"people": report.people_to_dict(clusters)}


COMMANDS = {"dedup": run_dedup, "faces": run_faces}


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line interface."""
    parser = argparse.ArgumentParser(prog="photocull", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"photocull {__version__}")
    parser.add_argument("command", choices=[*COMMANDS, "all"], help="which step to run")
    parser.add_argument("folder", help="folder that contains the photos")
    parser.add_argument("--report", default="photocull_report.json",
                        help="where to write the JSON report")
    parser.add_argument("--review-dir", default="_review",
                        help="folder that receives cleanup candidates when --apply is set")
    parser.add_argument("--apply", action="store_true",
                        help="move redundant duplicates into the review folder (never deletes)")
    parser.add_argument("--hash-only", action="store_true",
                        help="dedup with perceptual hashes only (no AI model, fastest)")
    parser.add_argument("--hash-threshold", type=int, default=4,
                        help="max Hamming distance for an exact-duplicate match")
    parser.add_argument("--similarity-threshold", type=float, default=0.93,
                        help="min cosine similarity for a near-duplicate match")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the selected command(s), and write the report."""
    args = build_parser().parse_args(argv)

    photo_paths = scan_images(args.folder)
    print(f"Scanned {len(photo_paths)} photo(s) in {args.folder}")
    if not photo_paths:
        return 0

    # "all" runs every command in a fixed order and merges their report sections.
    selected_commands = list(COMMANDS) if args.command == "all" else [args.command]
    combined_report: dict = {"folder": str(args.folder), "photo_count": len(photo_paths)}
    for command_name in selected_commands:
        combined_report.update(COMMANDS[command_name](photo_paths, args))
        # With --apply an earlier step may have moved photos into the review
        # folder, so later steps must only see the photos that are still here.
        photo_paths = [path for path in photo_paths if path.exists()]

    report_path = report.write_report(combined_report, args.report)
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
