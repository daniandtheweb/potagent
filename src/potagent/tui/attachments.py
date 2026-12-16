"""Image attachments in the TUI prompt: dropped files, clipboard paste, and chips."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from potagent.images import (
    MAX_IMAGE_BYTES,
    ImageAttachment,
    build_user_content,
    format_image_size,
    image_label,
    load_image_file,
    next_image_number,
    parse_pasted_image_paths,
    sniff_image_mime,
    split_user_content,
)
from potagent.skills import collapse_skill_block
from potagent.ui.prompt import image_chip, sanitize_prompt_text, split_image_chips

if TYPE_CHECKING:
    from potagent.tui.app import InlineTUI


def _no_vision_notice(tui: InlineTUI) -> str:
    return f"{tui.active_model or 'This model'} has no vision support"


def _register_image(tui: InlineTUI, image: ImageAttachment) -> int:
    number = next_image_number(tui.messages, taken=tui._images)
    tui._images[number] = image
    return number


def attach_images(tui: InlineTUI, images: list[ImageAttachment]) -> None:
    """Put a chip for each image at the prompt cursor."""
    labels: list[str] = []
    for image in images:
        number = _register_image(tui, image)
        tui._prompt.insert_image(number)
        tui._prompt.insert(" ")
        labels.append(image_label(number))
    size = format_image_size(sum(image.size for image in images))
    tui._hint_notice = f"Attached {' '.join(labels)} ({size})"


def paste_text(tui: InlineTUI, text: str) -> None:
    """Insert pasted text, or attach the images when it is paths to image files.

    A file dragged into the terminal arrives as a paste of its path.
    """
    paths = parse_pasted_image_paths(text, tui.config.workspace)
    if not paths:
        tui._prompt.insert(text)
        return
    if tui.vision is False:
        tui._prompt.insert(text)
        tui._hint_notice = _no_vision_notice(tui)
        return
    try:
        images = [load_image_file(path) for path in paths]
    except ValueError as exc:
        tui._prompt.insert(text)
        tui._hint_notice = str(exc)
        return
    attach_images(tui, images)


def paste_clipboard_image(tui: InlineTUI) -> None:
    """Attach the image on the system clipboard, if there is one."""
    if tui.vision is False:
        tui._hint_notice = _no_vision_notice(tui)
        return
    data = tui._clipboard_image_fn()
    mime = sniff_image_mime(data) if data else None
    if not data or mime is None:
        tui._hint_notice = "No image in clipboard"
        return
    if len(data) > MAX_IMAGE_BYTES:
        limit_mb = MAX_IMAGE_BYTES // (1024 * 1024)
        tui._hint_notice = f"Clipboard image too large (over {limit_mb} MB)"
        return
    attach_images(tui, [ImageAttachment.from_bytes(mime, data)])


def resolve_prompt(
    tui: InlineTUI, prompt_text: str
) -> tuple[str, str | list[dict[str, Any]]]:
    """Turn submitted prompt text into (text to show, user message content)."""
    return build_user_content(split_image_chips(prompt_text), tui._images)


def prompt_text_from_content(tui: InlineTUI, content: Any) -> str:
    """Prompt text for a sent user message, its images back as chips.

    Used when branching from an earlier prompt, also in a resumed session
    whose images this run has never seen.
    """
    out: list[str] = []
    for part in split_user_content(content):
        if isinstance(part, str):
            # A skill's instructions sit at the start, before any image
            text = part if out else collapse_skill_block(part)
            out.append(sanitize_prompt_text(text))
            continue
        number, image = part
        if tui._images.get(number, image) != image:
            number = _register_image(tui, image)
        tui._images[number] = image
        out.append(image_chip(number))
    return "".join(out)
