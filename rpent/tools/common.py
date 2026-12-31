# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared file tools with run-owned memory authorization."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from rpent.tools.base import ToolResult, tool
from rpent.tools.observation import MAX_IMAGE_BYTES, CameraMetadata
from rpent.utils.image import infer_image_media_type, png_shape, read_image_shape
from rpent.utils.logging import get_output_dir

if TYPE_CHECKING:
    from rpent.memory import MemoryManager


class _WriteAccessDenied(PermissionError):
    """A file write was refused before any filesystem mutation."""


class CommonTools:
    """Bind common tools to the current run's memory access policy."""

    def __init__(self, *, memory: MemoryManager | None) -> None:
        self._memory = memory
        self._file_lock = threading.Lock()

    @property
    def _file_memory(self) -> MemoryManager:
        if self._memory is None:
            raise ValueError("File tools require task memory")
        return self._memory

    @tool(readonly=True)
    def read_text_file(self, path: str, max_chars: int = 40000) -> ToolResult:
        """Read a UTF-8 text file. Use for past recipe JSONLs, audit JSONs, and memory files. Large files are truncated. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable.

        Args:
            path: Absolute or repo-relative path
            max_chars: Max chars (default 40000)
        """
        memory = self._file_memory
        resolved = memory.authorize_read(path)
        if not resolved.exists():
            return ToolResult(data={"error": f"file not found: {resolved}"})
        if resolved.is_dir():
            return ToolResult(data={"error": f"is a directory: {resolved}"})
        try:
            relative = resolved.relative_to(memory.root).as_posix()
        except ValueError:
            relative = None
        if relative is not None and relative in memory.binary_contents:
            return ToolResult(
                data={
                    "error": f"binary memory image; use read_image_file instead: {resolved}"
                }
            )

        with self._file_lock:
            text = resolved.read_text(encoding="utf-8", errors="replace")
        content = text
        if len(text) > max_chars:
            content = text[:max_chars] + (
                f"\n\n[TRUNCATED — file is {len(text)} chars, showed first {max_chars}]"
            )
        memory.record_read(resolved, content)
        return ToolResult(
            data={"path": str(resolved), "size": len(text), "content": content}
        )

    @tool(readonly=True)
    def read_image_file(self, path: str) -> ToolResult:
        """View a listed memory image for positioning and camera guidance.

        Args:
            path: Absolute or repo-relative path to a listed memory image.
        """
        memory = self._file_memory
        resolved = memory.authorize_read(path)
        if not resolved.exists():
            return ToolResult(data={"error": f"file not found: {resolved}"})
        if resolved.is_dir():
            return ToolResult(data={"error": f"is a directory: {resolved}"})

        # Use the verified snapshot so a second disk read cannot race a file change.
        try:
            raw = memory.binary_contents[resolved.relative_to(memory.root).as_posix()]
        except (KeyError, ValueError) as exc:
            raise PermissionError(f"not a selected memory image: {path}") from exc
        if len(raw) > MAX_IMAGE_BYTES:
            return ToolResult(
                data={"error": f"image exceeds {MAX_IMAGE_BYTES} bytes: {resolved}"}
            )

        # Unknown headers default to PNG in the MIME helper, so require its IHDR.
        media_type = infer_image_media_type(raw)
        shape = png_shape(raw) if media_type == "image/png" else read_image_shape(raw)
        if shape is None:
            return ToolResult(
                data={"error": f"invalid or unsupported image: {resolved}"}
            )

        memory.record_read(resolved, raw)
        metadata = CameraMetadata(
            camera=None,
            step=None,
            image_shape=shape,
            media_type=media_type,
            artifact=resolved.name,
            description=f"Memory image: {resolved.name}",
        )
        return ToolResult.from_images(
            {"path": str(resolved), "size": len(raw)}, [(raw, metadata)]
        )

    @tool(readonly=True, uncertain_on_error=True)
    def write_text_file(self, path: str, content: str) -> ToolResult:
        """Write a UTF-8 text file (creates parent dirs). Use this to save the working recipe JSONL and the final audit JSON at the end of a successful run. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable."""
        try:
            resolved = self._file_memory.authorize_write(path)
        except PermissionError as exc:
            raise _WriteAccessDenied(str(exc)) from exc
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with self._file_lock:
            resolved.write_text(content, encoding="utf-8")
        return ToolResult(
            data={"path": str(resolved), "bytes_written": len(content.encode("utf-8"))}
        )

    @tool(readonly=True)
    def list_dir(self, path: str = "") -> ToolResult:
        """List files in a directory (non-recursive). Default = {{output_dir}}. Use to inspect the working directory or discover existing resource files. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable.

        Args:
            path: Default: {{output_dir}}
        """
        resolved, files = self._file_memory.list_directory(path or get_output_dir())
        if files is None:
            return ToolResult(data={"error": f"directory not found: {resolved}"})
        return ToolResult(
            data={"path": str(resolved), "count": len(files), "files": files}
        )

    @tool(readonly=True)
    def finish(self, status: str, summary: str) -> ToolResult:
        """Call when the task is complete or unrecoverable. Halts the agent loop. Save any artifacts (recipe, audit) BEFORE calling finish.

        Args:
            status: Outcome, e.g. 'success', 'failure', or 'stuck'.
            summary: Short natural-language summary of the run.
        """
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})
