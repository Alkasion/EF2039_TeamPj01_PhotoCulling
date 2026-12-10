"""PhotoCull web UI (Gradio). Start it with ``python app.py``.

The UI is a thin layer over the same pipelines the command line uses:

* tab "Duplicates"        -> photocull.duplicates.pipeline.find_duplicate_groups
* tab "People"            -> photocull.faces.pipeline.cluster_faces

The file has three parts, kept apart on purpose:

1. formatting functions - turn pipeline results into plain lists for the UI,
2. handler functions    - run one pipeline and return plain data and a message,
3. ``build_ui``         - the only place that creates Gradio components.

Parts 1 and 2 do not use Gradio, so they are unit tested without a server.
Each handler imports its pipeline lazily and reports a missing optional
library as a message, so one tab keeps working when another tab's AI model is
not installed. Everything runs on this computer; no photo is uploaded.
"""

import tempfile
from pathlib import Path

from photocull.io_utils import move_to_review, preview_path, scan_images
from photocull.types import (
    DuplicateGroup,
    PersonCluster,
)

# Shown next to the move button and after moving, so the user is never unsure.
MOVE_NOTE = "Files are MOVED into the review folder, never deleted. You can move them back by hand."

NO_PHOTOS_MESSAGE = "No photos loaded. Enter a folder and press Scan first."

# Browsers cannot show HEIC or camera RAW files, so JPEG previews of those are
# written here (a temporary folder on this computer, outside the photo folder).
PREVIEW_CACHE_DIR = Path(tempfile.gettempdir()) / "photocull_previews"


def display_path(path: str | Path) -> str:
    """Return a browser-displayable path for a photo (JPEG preview for HEIC/RAW).

    If the preview cannot be made (for example rawpy is not installed), the
    original path is returned so the gallery still lists the file.
    """
    try:
        return str(preview_path(path, PREVIEW_CACHE_DIR))
    except (ImportError, OSError, ValueError) as error:
        print(f"[ui] warning: no preview for {path} ({error})")
        return str(path)


# --------------------------------------------------------------------------
# Part 1: formatting functions (pipeline results -> plain lists for the UI)
# --------------------------------------------------------------------------

def duplicate_gallery_items(groups: list[DuplicateGroup]) -> list[tuple[str, str]]:
    """Return (image path, caption) pairs, group by group, best shot first."""
    gallery_items = []
    for group in groups:
        gallery_items.append((display_path(group.best), f"Group {group.group_id} ({group.kind}) - BEST, keep"))
        for redundant_path in group.redundant:
            gallery_items.append((display_path(redundant_path), f"Group {group.group_id} ({group.kind}) - redundant"))
    return gallery_items


def redundant_photo_paths(groups: list[DuplicateGroup]) -> list[str]:
    """Return the paths of all photos that are not the best shot of their group."""
    return [str(path) for group in groups for path in group.redundant]


def people_gallery_items(clusters: list[PersonCluster]) -> list[tuple[str, str]]:
    """Return (image path, caption) pairs: every photo of every person cluster."""
    gallery_items = []
    for cluster in clusters:
        # person_id -1 is reserved for faces that did not fit any cluster.
        person_label = "Unclustered" if cluster.person_id < 0 else f"Person {cluster.person_id}"
        for photo_path in cluster.photos:
            gallery_items.append((display_path(photo_path), person_label))
    return gallery_items


# --------------------------------------------------------------------------
# Part 2: handler functions (one user action each, no Gradio code)
# --------------------------------------------------------------------------

def scan_folder(folder_text: str) -> tuple[list[Path], str]:
    """List the photos in a folder. Returns (photo paths, status message)."""
    if not folder_text or not folder_text.strip():
        return [], "Please enter the path of a photo folder."

    try:
        photo_paths = scan_images(Path(folder_text.strip()).expanduser())
    except NotADirectoryError:
        return [], f"Not a folder: {folder_text.strip()}"
    return photo_paths, f"Found {len(photo_paths)} photo(s)."


def run_duplicates(
    photo_paths: list[Path], hash_only: bool
) -> tuple[list[tuple[str, str]], list[str], str]:
    """Find duplicate groups. Returns (gallery items, redundant paths, message)."""
    if not photo_paths:
        return [], [], NO_PHOTOS_MESSAGE

    # A missing optional library must not crash the UI: report it instead.
    try:
        from photocull.duplicates.pipeline import find_duplicate_groups

        groups = find_duplicate_groups(photo_paths, use_embeddings=not hash_only)
    except ImportError as error:
        return [], [], (f"Duplicate search is unavailable: {error}. "
                        "Tick 'hash only' to search without the AI model.")

    redundant_paths = redundant_photo_paths(groups)
    message = f"{len(groups)} duplicate group(s), {len(redundant_paths)} redundant photo(s)."
    return duplicate_gallery_items(groups), redundant_paths, message


def move_redundant_photos(redundant_paths: list[str], review_dir: str) -> tuple[list[str], str]:
    """Move redundant photos to ``<review_dir>/duplicates``; nothing is deleted.

    Returns (remaining redundant paths, message). The remaining list is empty,
    so pressing the button twice cannot move anything a second time.
    """
    target_dir = Path(review_dir) / "duplicates"
    moved_count = 0
    for redundant_path in redundant_paths:
        # Skip files the user already moved or renamed outside the app.
        if Path(redundant_path).is_file():
            move_to_review(redundant_path, target_dir)
            moved_count += 1
    return [], f"Moved {moved_count} photo(s) to {target_dir}. {MOVE_NOTE}"


def run_people(photo_paths: list[Path]) -> tuple[list[tuple[str, str]], str]:
    """Cluster faces by person. Returns (gallery items, message)."""
    if not photo_paths:
        return [], NO_PHOTOS_MESSAGE

    try:
        from photocull.faces.pipeline import cluster_faces

        clusters = cluster_faces(photo_paths)
    except ImportError as error:
        return [], f"Face clustering is unavailable: {error}"

    person_count = sum(1 for cluster in clusters if cluster.person_id >= 0)
    return people_gallery_items(clusters), f"{person_count} person cluster(s) found."


def run_people_albums(photo_paths):
    """Return album metadata without retaining biometric embeddings in UI state."""
    if not photo_paths:
        return [], [], NO_PHOTOS_MESSAGE
    from photocull.faces.pipeline import cluster_faces
    try:
        clusters = cluster_faces(photo_paths)
    except ImportError as error:
        return [], [], f"Face clustering is unavailable: {error}"
    albums = []
    for c in clusters:
        label = "Needs review (not one person)" if c.person_id < 0 else f"Person {c.person_id + 1:02d}"
        albums.append({"id": c.person_id, "label": label, "photos": [str(p) for p in c.photos]})
    covered = {p for a in albums for p in a['photos']}
    missing = [str(p) for p in photo_paths if str(p) not in covered]
    if missing:
        albums.append({"id": -2, "label": "No usable face / unreadable", "photos": missing})
    covers = [(display_path(a['photos'][0]), f"{a['label']} · {len(a['photos'])} photos") for a in albums if a['photos']]
    count = sum(a['id'] >= 0 for a in albums)
    return albums, covers, f"{count} person album(s). Select an album cover to view its photos."


def select_album(albums, index):
    if not isinstance(index, int) or not 0 <= index < len(albums):
        return [], "Select an album"
    a = albums[index]
    return [(display_path(p), Path(p).name) for p in a['photos']], f"### {a['label']} — {len(a['photos'])} photos"


def export_albums_ui(albums, source_folder, output_folder):
    from datetime import datetime
    from tempfile import mkdtemp
    from photocull.faces.export import copy_without_overwriting
    if not albums or not source_folder.strip() or not output_folder.strip():
        return "Scan photos and enter an album output folder first."
    source = Path(source_folder).expanduser().resolve()
    root = Path(output_folder).expanduser().resolve()
    if root == source or source in root.parents:
        return "Choose an output folder outside the scanned photo folder."
    root.mkdir(parents=True, exist_ok=True)
    target = Path(mkdtemp(prefix="PhotoCull_" + datetime.now().strftime("%Y%m%d_") , dir=root))
    for a in albums:
        name = f"person_{a['id'] + 1:02d}" if a['id'] >= 0 else ("needs_review" if a['id'] == -1 else "no_usable_face")
        folder = target / name
        folder.mkdir()
        for p in a['photos']:
            if Path(p).is_file():
                copy_without_overwriting(Path(p), folder)
    return f"Albums copied to {target}. Originals unchanged."


# --------------------------------------------------------------------------
# Part 3: the Gradio layout (the only code that needs the gradio package)
# --------------------------------------------------------------------------

def build_ui():
    """Create the Gradio Blocks app and connect the buttons to the handlers."""
    import gradio as gr

    with gr.Blocks(title="PhotoCull") as demo:
        gr.Markdown("# PhotoCull\nLocal photo culling. Your photos never leave this computer.")

        # Inputs shared by every tab.
        with gr.Row():
            folder_box = gr.Textbox(label="Photo folder", placeholder="/path/to/photos", scale=3)
            review_dir_box = gr.Textbox(label="Review folder", value="_review", scale=1)
        scan_button = gr.Button("Scan", variant="primary")
        scan_status = gr.Markdown()

        # Values kept between button clicks (not shown on the page).
        photo_paths_state = gr.State([])
        redundant_paths_state = gr.State([])

        with gr.Tab("Duplicates"):
            hash_only_box = gr.Checkbox(label="hash only (fast, no AI model)", value=False)
            duplicates_status = gr.Markdown()
            duplicates_gallery = gr.Gallery(label="Duplicate groups (best shot is labelled)", columns=4)
            gr.Markdown(MOVE_NOTE)
            move_button = gr.Button("Move redundant photos to review folder")
            move_status = gr.Markdown()

        with gr.Tab("People"):
            people_status = gr.Markdown()
            albums_state = gr.State([])
            people_button = gr.Button("Scan people only", variant="primary")
            album_covers = gr.Gallery(label="Person albums — click a cover", columns=4, allow_preview=False)
            album_heading = gr.Markdown("Select an album")
            people_gallery = gr.Gallery(label="Selected album", columns=4)
            album_output = gr.Textbox(label="Album output folder (outside photo folder)", value=str(Path.home() / "PhotoCull_Albums"))
            export_button = gr.Button("Copy all albums to folders")
            export_status = gr.Markdown()

        # "Scan" lists the photos, then fills the tabs one after another, so a
        # slow or unavailable model in one tab does not block the others.
        scan_event = scan_button.click(
            scan_folder, inputs=folder_box, outputs=[photo_paths_state, scan_status]
        )
        scan_event.then(
            run_duplicates,
            inputs=[photo_paths_state, hash_only_box],
            outputs=[duplicates_gallery, redundant_paths_state, duplicates_status],
        ).then(
            run_people_albums,
            inputs=photo_paths_state,
            outputs=[albums_state, album_covers, people_status],
        )

        def on_album_select(albums, evt: gr.SelectData):
            return select_album(albums, evt.index)

        # Future annotations are resolved by Gradio using module globals.
        on_album_select.__annotations__["evt"] = gr.SelectData
        album_covers.select(on_album_select, inputs=albums_state, outputs=[people_gallery, album_heading])
        people_button.click(scan_folder, inputs=folder_box, outputs=[photo_paths_state, scan_status]).then(
            run_people_albums, inputs=photo_paths_state, outputs=[albums_state, album_covers, people_status]
        ).then(lambda: ([], "Select an album"), outputs=[people_gallery, album_heading])
        scan_button.click(lambda: ([], "Select an album"), outputs=[people_gallery, album_heading])
        export_button.click(export_albums_ui, inputs=[albums_state, folder_box, album_output], outputs=export_status)

        # Move redundant photos only on request.
        move_button.click(
            move_redundant_photos,
            inputs=[redundant_paths_state, review_dir_box],
            outputs=[redundant_paths_state, move_status],
        )

    return demo


if __name__ == "__main__":
    # share=False keeps the app on this computer (http://127.0.0.1:7860).
    build_ui().launch(share=False)
