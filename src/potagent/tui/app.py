"""InlineTUI controller: lifecycle, event loop, key dispatch, and delegation."""

from __future__ import annotations

import copy
import os
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from potagent import __version__
from potagent.config import Config
from potagent.images import ImageAttachment
from potagent.paths import GitInfo, detect_git_info
from potagent.providers.llamacpp.client import LlamaClient
from potagent.providers.llamacpp.thinking import merge_thinking_defaults
from potagent.providers.types import ModelInfo, ServerInfo, ThinkingCaps
from potagent.sessions import (
    LoadedSession,
    SessionRecorder,
    SessionSummary,
    load_session,
)
from potagent.skills import SkillScan, is_skill_command, load_skills, skill_dirs
from potagent.tools.registry import build_default_registry
from potagent.tools.spec import TodoItem
from potagent.tree import ChatEntry, ConversationTree
from potagent.tui import attachments as tui_attachments
from potagent.tui import commands as tui_commands
from potagent.tui import model_loading
from potagent.tui import mouse as tui_mouse
from potagent.tui import sessions as tui_sessions
from potagent.tui import streaming as tui_streaming
from potagent.tui import view as tui_view
from potagent.tui.completions import CompletionMenu, accepted_text, parse_index
from potagent.tui.overlays.base import OverlayBox
from potagent.tui.overlays.model_picker import open_model_picker
from potagent.tui.overlays.session_picker import open_session_picker
from potagent.ui.ansi import (
    DIM,
    RESET,
    YELLOW,
    copy_to_clipboard,
    read_clipboard_image,
    truncate_display,
)
from potagent.ui.banner import render_banner, render_duomo_vecchio_icon
from potagent.ui.footer import CompletionItem, StatusBar
from potagent.ui.input import TerminalError, TTYKeyReader, _raw_input_mode
from potagent.ui.prompt import (
    PromptBuffer,
    expand_image_chips,
    sanitize_prompt_text,
)
from potagent.ui.selection import RowMeta, Selection

CTRL_C_EXIT_WINDOW = 0.8
CTRL_C_NOTICE = "Press Ctrl+C again to exit"


def _resolve_initial_caps(
    server: ServerInfo, thinking_caps: ThinkingCaps | None
) -> ThinkingCaps:
    if thinking_caps is not None:
        return thinking_caps
    if server.mode == "single" and server.thinking_caps.known:
        return server.thinking_caps
    return ThinkingCaps()


class InlineTUI:
    """Full-window boxed terminal UI with bottom prompt and copy-on-selection."""

    def __init__(
        self,
        *,
        config: Config,
        client: LlamaClient,
        server: ServerInfo,
        models: list[ModelInfo],
        active_model: str | None,
        n_ctx: int | None,
        thinking_caps: ThinkingCaps | None = None,
        vision: bool | None = None,
        sessions_dir: Path | None = None,
        initial_session: LoadedSession | None = None,
        open_resume_on_start: bool = False,
        out: TextIO | None = None,
        key_reader: Callable[[], tuple[str, str]] | None = None,
        size_fn: Callable[[], tuple[int, int]] | None = None,
        clipboard_fn: Callable[[str], None] | None = None,
        clipboard_image_fn: Callable[[], bytes | None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.server = server
        self.models = models
        self.active_model = active_model
        self.n_ctx = n_ctx
        base_caps = _resolve_initial_caps(server, thinking_caps)
        self.thinking_caps: ThinkingCaps = self._merge_caps_for_model(
            base_caps, active_model
        )
        # Whether the active model takes images; None when the server does
        # not say, in which case images are sent and the server decides.
        self.vision = vision
        self.messages: list[dict[str, Any]] = []
        if config.system_prompt:
            self.messages.append({"role": "system", "content": config.system_prompt})
        self._tree = ConversationTree(system_messages=self.messages)
        self._sessions_dir: Path | None = (
            sessions_dir if sessions_dir is not None else config.sessions_dir
        )
        self._initial_session = initial_session
        self._open_resume_on_start = open_resume_on_start
        self._session: SessionRecorder | None = (
            SessionRecorder(
                sessions_dir=self._sessions_dir,
                workspace=config.workspace,
                system_messages=self.messages,
            )
            if self._sessions_dir is not None
            else None
        )

        self.last_total_tokens = 0
        self.last_prompt_per_sec: float | None = None
        self.last_tok_per_sec: float | None = None
        self.out = out or sys.stdout
        self._key_reader = key_reader
        self._size_fn = size_fn or (
            lambda: tuple(shutil.get_terminal_size(fallback=(80, 24)))
        )
        self._clipboard_fn = clipboard_fn or (
            lambda txt: copy_to_clipboard(txt, self.out)
        )
        self._clipboard_image_fn = clipboard_image_fn or read_clipboard_image
        self._clock_fn = clock_fn or time.monotonic

        self._use_color = (
            hasattr(self.out, "isatty")
            and self.out.isatty()
            and not os.environ.get("NO_COLOR")
        )
        self._prompt = PromptBuffer()
        # Images attached in this run, by the number on their prompt chip.
        # Kept after sending so a prompt recalled from history still has them.
        self._images: dict[int, ImageAttachment] = {}
        self._resize_flag = [False]
        self._chat_entries: list[ChatEntry] = []
        self._next_entry_id = 1
        self._streaming_reasoning = ""
        self._streaming_text = ""
        self._streaming_thinking_collapsed = config.collapse_thinking
        self._scroll_offset = 0
        # Scrolled up, the text the view stays on while the chat grows, and
        # whether it has grown below the view since the view left the bottom
        self._scroll_anchor: tui_view.ScrollAnchor | None = None
        self._new_output_below = False
        self._status_note: str | None = None
        self._hint_notice: str | None = None
        self._last_ctrl_c_time = 0.0
        self._last_click_time = 0.0
        self._last_click_pos: tuple[int, int] | None = None
        self._click_count = 0
        self._loading_model: str | None = None
        # Last model known to be usable; restored when a /model load fails.
        self._ready_model: str | None = active_model
        # The box drawn over the chat while one is open, and where the last
        # frame drew it, as (top, left, height, width)
        self._overlay: OverlayBox | None = None
        self._overlay_rect: tuple[int, int, int, int] | None = None
        self._load_gen = 0
        self._loading_done = threading.Event()
        self._loading_done.set()
        self._pending_prompts: list[str] = []
        self._wake_flag = [False]
        # True only while keys come from the real terminal; blocking server
        # requests are then run off the main thread so Esc can interrupt them.
        self._poll_stdin = False
        self._selection: Selection | None = None
        self._selecting = False
        # Where a selection started, as a number of rows above the last chat
        # line. The start then follows its text when the chat scrolls.
        self._select_anchor: int | None = None
        # The way the chat scrolls while a selection is dragged against the
        # top (1) or the bottom (-1) of the chat, and when it last did
        self._drag_edge = 0
        self._autoscrolled_at = 0.0
        # Rows of the last frame that show the chat
        self._chat_height = 0
        self._last_frame_plain: list[str] = []
        self._last_frame_meta: list[RowMeta] = []
        self._tty_reader: TTYKeyReader | None = None
        # The sessions last listed for the /resume completions, and when
        self._listed_sessions: list[SessionSummary] = []
        self._sessions_listed_at = float("-inf")
        self._code_scrolls: dict[str, int] = {}
        self._code_contents: dict[str, str] = {}
        self._code_max_scrolls: dict[str, int] = {}
        self._code_unpinned: set[str] = set()
        self._code_snap_bottom: set[str] = set()
        self._copied_code_id: str | None = None
        self._copied_code_until = 0.0
        self._completion_menu = CompletionMenu()
        self._tools = build_default_registry(
            config.workspace,
            enable_web=config.enable_web,
            read_only=config.read_only,
        )
        self._tools_enabled = config.enable_tools
        # Scanned once here and again on /reload
        self._skills: SkillScan = self._scan_skills()
        self._todos: list[TodoItem] = []
        self._todos_collapsed = False
        self._streaming_tool_calls: list[tuple[str, str]] = []
        self._toggled_stream_tools: set[str] = set()
        self._active_activity: str | None = None
        self._activity_started_at = 0.0
        self._activity_tick = 0
        self._active_tool_entry: ChatEntry | None = None
        self._active_tool_started_at = 0.0
        self._render_lock = threading.RLock()
        self._git_info: GitInfo = detect_git_info(self.config.workspace)
        self._git_checked_at = time.monotonic()

    def _scan_skills(self) -> SkillScan:
        return load_skills(
            skill_dirs(self.config.workspace, self.config.user_skills_dir)
        )

    def _show_skill_warnings(self) -> None:
        for warning in self._skills.warnings:
            self._append_chat(self._c(DIM, f"Skill {warning}"))
        if self._skills.warnings:
            self._append_chat("")

    def _c(self, code: str, text: str) -> str:
        return f"{code}{text}{RESET}" if self._use_color else text

    def _get_size(self) -> tuple[int, int]:
        cols, rows = self._size_fn()
        return max(24, cols), max(8, rows)

    def _append_chat(self, *lines: str) -> None:
        for line in lines:
            self._chat_entries.append(ChatEntry(kind="normal", text=line))

    def _append_stats(self, text: str) -> None:
        self._chat_entries.append(ChatEntry(kind="stats", text=text))

    def _append_user(self, text: str) -> None:
        self._chat_entries.append(ChatEntry(kind="user", text=text))
        self._chat_entries.append(ChatEntry(kind="normal", text=""))
        self._scroll_offset = 0

    def _append_thinking(self, text: str, *, collapsed: bool = False) -> None:
        eid = self._next_entry_id
        self._next_entry_id += 1
        self._chat_entries.append(
            ChatEntry(kind="thinking", text=text, entry_id=eid, collapsed=collapsed)
        )

    def _append_assistant(self, text: str) -> int:
        eid = self._next_entry_id
        self._next_entry_id += 1
        self._chat_entries.append(ChatEntry(kind="assistant", text=text, entry_id=eid))
        return eid

    def _append_tool(
        self,
        *,
        name: str,
        args_raw: str,
        status: str = "running",
        collapsed: bool | None = None,
    ) -> ChatEntry:
        eid = self._next_entry_id
        self._next_entry_id += 1
        entry = ChatEntry(
            kind="tool",
            text="",
            entry_id=eid,
            collapsed=self.config.collapse_tools if collapsed is None else collapsed,
            tool_name=name,
            tool_args=args_raw,
            tool_status=status,
        )
        self._chat_entries.append(entry)
        return entry

    def _append_context(
        self, *, title: str, body: str, collapsed: bool = False
    ) -> ChatEntry:
        eid = self._next_entry_id
        self._next_entry_id += 1
        entry = ChatEntry(
            kind="context",
            text=body,
            entry_id=eid,
            collapsed=collapsed,
            title=title,
        )
        self._chat_entries.append(entry)
        return entry

    def _is_block_copied(self, bid: str, now: float) -> bool:
        return self._copied_code_id == bid and now < self._copied_code_until

    def _store_block_state(
        self, bid: str, copy_txt: str, clamped: int, max_scroll: int
    ) -> None:
        self._code_contents[bid] = copy_txt
        self._code_scrolls[bid] = clamped
        self._code_max_scrolls[bid] = max_scroll

    def _clear_stream_buffers(self) -> None:
        """Drop what the step being streamed has shown so far."""
        self._streaming_reasoning = ""
        self._streaming_text = ""
        self._streaming_tool_calls.clear()
        self._toggled_stream_tools.clear()
        self._streaming_thinking_collapsed = self.config.collapse_thinking

    def _reset_view_caches(self) -> None:
        self._code_scrolls.clear()
        self._code_contents.clear()
        self._code_max_scrolls.clear()
        self._code_unpinned.clear()
        self._code_snap_bottom.clear()
        self._copied_code_id = None
        self._clear_stream_buffers()
        self._active_activity = None
        self._activity_started_at = 0.0
        self._active_tool_entry = None
        self._active_tool_started_at = 0.0
        self._scroll_offset = 0
        self._selection = None
        self._selecting = False

    @property
    def _read_only(self) -> bool:
        return self._tools.read_only

    @_read_only.setter
    def _read_only(self, value: bool) -> None:
        self._tools.read_only = value

    @property
    def saved_session_id(self) -> str | None:
        """Return session UUID if at least one turn was saved to disk."""
        if self._session is not None and self._session.saved:
            return self._session.session_id
        return None

    def _model_info(self, model_id: str | None) -> ModelInfo | None:
        return next((m for m in self.models if m.id == model_id), None)

    def _merge_caps_for_model(
        self, caps: ThinkingCaps, model_id: str | None
    ) -> ThinkingCaps:
        if not model_id:
            return caps
        return merge_thinking_defaults(caps, self._model_info(model_id))

    def _refresh_git_info(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._git_checked_at) < 1.0:
            return
        info = detect_git_info(self.config.workspace)
        with self._render_lock:
            self._git_info = info
            self._git_checked_at = now

    def _init_banner(self) -> None:
        banner_lines = render_banner(
            version=__version__,
            server_url=self.config.server_url,
            server_label=self.server.display_label,
            icon=render_duomo_vecchio_icon(use_color=self._use_color),
            use_color=self._use_color,
        )
        self._append_chat(*banner_lines)
        self._tree.set_root_snapshot(
            messages=self.messages,
            chat_entries=self._chat_entries,
            next_entry_id=self._next_entry_id,
        )

    # Delegators to specialized submodules (preserve spy hooks & clean deps)

    def _implicit_system_prompt(self) -> str | None:
        return tui_view.implicit_system_prompt(self)

    def _active_tool_schemas(self) -> list[dict[str, Any]] | None:
        return tui_view.active_tool_schemas(self)

    def _build_status_bar(self) -> StatusBar:
        return tui_view.build_status_bar(self)

    def _render_frame(
        self,
        bottom_lines: list[str],
        c_row: int,
        c_col: int,
        menu_lines: Sequence[str] = (),
        *,
        bottom_meta: Sequence[RowMeta] | None = None,
    ) -> None:
        tui_view.render_frame(
            self,
            bottom_lines,
            c_row,
            c_col,
            menu_lines,
            bottom_meta=bottom_meta,
        )

    def _draw_footer(self) -> None:
        tui_view.draw_footer(self)

    def _finalize_stream_code_blocks(
        self, entry_id: int | None, assistant_text: str
    ) -> None:
        tui_view.finalize_stream_code_blocks(self, entry_id, assistant_text)

    def _scroll_lines(self, delta: int) -> None:
        tui_mouse.scroll_lines(self, delta)

    def _handle_mouse(self, seq: str) -> bool:
        return tui_mouse.handle_mouse(self, seq)

    def _start_new_session(self) -> None:
        tui_sessions.start_new_session(self)

    def _apply_loaded_session(self, loaded: LoadedSession) -> None:
        tui_sessions.apply_loaded_session(self, loaded)

    def _resume_session_path(self, path: Path) -> None:
        tui_sessions.resume_session_path(self, path)

    def _navigate_to_tree_node(self, node_id: int) -> None:
        tui_sessions.navigate_to_tree_node(self, node_id)

    def _server_call(self, fn: Callable[[], Any], *, note: str) -> Any:
        return tui_streaming.run_server_call(self, fn, note=note)

    def _switch_and_load_model(self, target_id: str) -> None:
        model_loading.switch_and_load_model(self, target_id)

    def _handle_slash(
        self,
        line: str,
        next_key: Callable[[], tuple[str, str]],
        *,
        poll_stdin: bool = False,
    ) -> bool:
        return tui_commands.handle_slash(self, line, next_key, poll_stdin=poll_stdin)

    def _run_compact(self, *, focus: str = "", poll_stdin: bool = False) -> None:
        tui_streaming.run_compact(self, focus=focus, poll_stdin=poll_stdin)

    def _run_stream_turn(self, user_text: str, *, poll_stdin: bool) -> None:
        tui_streaming.run_stream_turn(self, user_text, poll_stdin=poll_stdin)

    def run(self) -> None:
        """Run the full-window boxed terminal UI."""
        self._init_banner()
        if self._initial_session is not None:
            root_entries = copy.deepcopy(self._chat_entries)
            root_next = self._next_entry_id
            loaded = (
                load_session(
                    self._initial_session.summary.path,
                    root_entries=root_entries,
                    root_next_entry_id=root_next,
                )
                if self._initial_session.summary.path.is_file()
                else self._initial_session
            )
            self._apply_loaded_session(loaded)
        self._show_skill_warnings()
        if self._key_reader is not None:
            self._run_loop(self._key_reader, poll_stdin=False)
            return

        try:
            if not sys.stdin.isatty():
                raise TerminalError(
                    "Interactive TUI requires a TTY. "
                    "Use -p/--prompt for non-interactive mode."
                )
            fd = sys.stdin.fileno()
        except (OSError, ValueError, AttributeError) as exc:
            raise TerminalError(
                "Interactive TUI requires a TTY. "
                "Use -p/--prompt for non-interactive mode."
            ) from exc

        sigwinch = getattr(signal, "SIGWINCH", None)
        old_sigwinch = None
        if (
            sigwinch is not None
            and threading.current_thread() is threading.main_thread()
        ):
            old_sigwinch = signal.getsignal(sigwinch)
            signal.signal(
                sigwinch,
                lambda _sig, _frame: self._resize_flag.__setitem__(0, True),
            )

        try:
            reader = TTYKeyReader(fd, self._resize_flag, self._wake_flag)
            self._tty_reader = reader
            with _raw_input_mode(fd, self.out):
                self._run_loop(reader.read_next, poll_stdin=True)
        finally:
            self._tty_reader = None
            if sigwinch is not None and old_sigwinch is not None:
                signal.signal(sigwinch, old_sigwinch)

    def _drain_pending_prompts(self, *, poll_stdin: bool) -> None:
        while True:
            with self._render_lock:
                if self._loading_model is not None or not self._pending_prompts:
                    return
                next_prompt = self._pending_prompts.pop(0)
            self._run_stream_turn(next_prompt, poll_stdin=poll_stdin)

    def _handle_ctrl_c(self) -> bool:
        if self._prompt.text:
            self._prompt.clear()
            self._last_ctrl_c_time = 0.0
            self._hint_notice = None
            return False
        now = self._clock_fn()
        if (
            self._last_ctrl_c_time > 0.0
            and (now - self._last_ctrl_c_time) <= CTRL_C_EXIT_WINDOW
        ):
            return True
        self._last_ctrl_c_time = now
        self._hint_notice = CTRL_C_NOTICE
        # The key reader waits for input, so it is woken once the window
        # has passed, to take the notice away.
        timer = threading.Timer(CTRL_C_EXIT_WINDOW + 0.05, self._wake_key_reader)
        timer.daemon = True
        timer.start()
        return False

    def _wake_key_reader(self) -> None:
        self._wake_flag[0] = True

    def _expire_ctrl_c_notice(self) -> None:
        """Take the Ctrl+C notice away once its window has passed."""
        if self._last_ctrl_c_time <= 0.0:
            return
        if self._clock_fn() - self._last_ctrl_c_time <= CTRL_C_EXIT_WINDOW:
            return
        self._last_ctrl_c_time = 0.0
        if self._hint_notice == CTRL_C_NOTICE:
            self._hint_notice = None

    def _handle_nav_key(self, kind: str) -> bool:
        if kind == "page_up":
            _cols, rows = self._get_size()
            self._scroll_lines(max(1, (rows - 5) // 2))
            return True
        if kind == "page_down":
            _cols, rows = self._get_size()
            self._scroll_lines(-max(1, (rows - 5) // 2))
            return True
        if kind == "ctrl+end":
            self._scroll_offset = 0
            return True
        if kind == "ctrl+l":
            self._start_new_session()
            return True
        return False

    def _handle_completion_key(self, kind: str, items: list[CompletionItem]) -> bool:
        if not items:
            return False
        menu = self._completion_menu
        if kind in ("up", "down"):
            menu.move(-1 if kind == "up" else 1, len(items))
            return True
        accept_right = kind == "right" and self._prompt.cursor == len(self._prompt.text)
        if kind == "tab" or accept_right:
            # With nothing highlighted, Tab takes the first item; Right
            # only takes a highlighted one.
            idx = menu.selected(items)
            if idx is None and kind == "right":
                return False
            chosen = items[idx or 0]
            self._prompt.set_text(sanitize_prompt_text(accepted_text(chosen)))
            return True
        if kind == "esc":
            menu.dismissed = True
            return True
        return False

    def _resolve_submitted_text(self, items: list[CompletionItem]) -> str | None:
        submitted = self._prompt.text.strip()
        idx = self._completion_menu.selected(items)
        if idx is not None and submitted:
            cand = items[idx].insert_text
            if cand.endswith(" "):
                self._prompt.set_text(sanitize_prompt_text(cand))
                return None
            sub_low = submitted.lower()
            cand_low = cand.lower()
            # A typed "#"/numeric argument (model index, tree node id) or an
            # argument that already equals one of the completions is the
            # user's explicit choice; the highlighted completion, picked by
            # substring match, must not replace it.
            typed_arg = submitted.split(" ", 1)[1].strip() if " " in submitted else ""
            raw_num = typed_arg.lstrip("#")
            explicit = parse_index(raw_num) is not None or (
                idx == 0 and any(it.insert_text.lower() == sub_low for it in items)
            )
            if (
                not explicit
                and sub_low != cand_low
                and (
                    " " not in submitted
                    or cand_low.startswith(submitted.split(" ", 1)[0].lower() + " ")
                )
            ):
                submitted = cand
        self._prompt.clear()
        return submitted or None

    def _submit_prompt(
        self,
        submitted: str,
        next_key: Callable[[], tuple[str, str]],
        *,
        poll_stdin: bool,
    ) -> bool:
        # Something sent goes back to the live end of the chat
        self._scroll_offset = 0
        # /skill:name is a prompt for the model, not a command
        if submitted.startswith("/") and not is_skill_command(submitted):
            return self._handle_slash(submitted, next_key, poll_stdin=poll_stdin)
        if self._loading_model is not None:
            with self._render_lock:
                self._pending_prompts.append(submitted)
                preview = truncate_display(expand_image_chips(submitted), 60)
                self._append_chat(
                    self._c(
                        DIM,
                        f'Queued while {self._loading_model} loads: "{preview}"',
                    ),
                    "",
                )
            return True
        if self.server.mode == "router" and self.active_model is None:
            self._append_chat(self._c(YELLOW, "Select a model first with /model."), "")
            open_model_picker(self, next_key)
            return True
        self._run_stream_turn(submitted, poll_stdin=poll_stdin)
        return True

    def _recall_prompt(self, step: int) -> None:
        """Browse the prompts sent on every branch of this session."""
        with self._render_lock:
            prompts = self._tree.sent_prompts()

        def entry(idx: int) -> str:
            return tui_sessions.prompt_text_for_node(self, prompts[idx])

        if step < 0:
            self._prompt.history_prev(len(prompts), entry)
        else:
            self._prompt.history_next(len(prompts), entry)

    def _apply_prompt_key(self, kind: str, val: str) -> None:
        if kind == "char":
            self._prompt.insert(val)
            return
        if kind == "paste":
            tui_attachments.paste_text(self, val)
            return
        if kind == "ctrl+v":
            tui_attachments.paste_clipboard_image(self)
            return
        if kind == "newline":
            self._prompt.insert("\n")
            return
        actions: dict[str, Callable[[], Any]] = {
            "backspace": self._prompt.backspace,
            "delete": self._prompt.delete,
            "left": self._prompt.move_left,
            "right": self._prompt.move_right,
            "home": self._prompt.move_home,
            "end": self._prompt.move_end,
            "up": lambda: self._recall_prompt(-1),
            "down": lambda: self._recall_prompt(1),
            "ctrl+u": self._prompt.clear,
            "ctrl+w": self._prompt.delete_word,
        }
        if (action := actions.get(kind)) is not None:
            action()

    def _process_key(
        self,
        kind: str,
        val: str,
        next_key: Callable[[], tuple[str, str]],
        *,
        poll_stdin: bool,
    ) -> bool:
        if kind == "tick":
            self._expire_ctrl_c_notice()
            tui_mouse.autoscroll_selection(self)
            return True
        if kind == "mouse":
            self._handle_mouse(val)
            return True
        if kind == "resize":
            self._selection = None
            return True

        self._selection = None
        self._selecting = False

        if kind == "ctrl+c":
            return not self._handle_ctrl_c()

        self._last_ctrl_c_time = 0.0
        self._hint_notice = None

        if kind in ("eof", "ctrl+d"):
            if kind == "ctrl+d" and self._prompt.text:
                self._prompt.delete()
                return True
            return False

        if self._handle_nav_key(kind):
            return True

        items = tui_view.active_completions(self)
        if self._handle_completion_key(kind, items):
            return True

        if kind == "esc" and self._loading_model is not None:
            model_loading.cancel_model_load(self)
            return True

        if kind == "enter":
            submitted = self._resolve_submitted_text(items)
            if submitted is not None:
                return self._submit_prompt(submitted, next_key, poll_stdin=poll_stdin)
            return True

        self._apply_prompt_key(kind, val)
        return True

    def _run_loop(
        self,
        next_key: Callable[[], tuple[str, str]],
        *,
        poll_stdin: bool,
    ) -> None:
        self._poll_stdin = poll_stdin
        if self._open_resume_on_start:
            self._open_resume_on_start = False
            if self._sessions_dir is not None:
                open_session_picker(self, next_key)
        if self.server.mode == "router" and self.active_model is None:
            open_model_picker(self, next_key)

        while True:
            self._drain_pending_prompts(poll_stdin=poll_stdin)
            self._draw_footer()
            kind, val = next_key()
            if not self._process_key(kind, val, next_key, poll_stdin=poll_stdin):
                break
