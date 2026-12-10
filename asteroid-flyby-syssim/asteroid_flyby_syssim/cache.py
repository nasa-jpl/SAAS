"""Versioned cache paths for generated flyby assets."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import platformdirs

APP_NAME = "asteroid-flyby-syssim"
APP_AUTHOR = "saas"
CACHE_VERSION = "v1"


def cache_root() -> Path:
    """Return the platform-specific application cache root."""
    path = Path(platformdirs.user_cache_path(APP_NAME, APP_AUTHOR))
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir(*parts: str, create: bool = True) -> Path:
    """Return a versioned cache directory, optionally without creating it."""
    root = cache_root() if create else Path(platformdirs.user_cache_path(APP_NAME, APP_AUTHOR))
    path = root / CACHE_VERSION
    if parts:
        path = path.joinpath(*parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def legacy_cache_root(app_name: str = "syssim-smad") -> Path:
    """Return an existing pre-versioned cache root without creating it."""
    return Path(platformdirs.user_cache_path(app_name, APP_AUTHOR))


@contextmanager
def atomic_output_path(destination: Path) -> Iterator[Path]:
    """Yield a temporary sibling path and atomically publish it on success."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def migrate_legacy_file(
    source: Path,
    destination: Path,
    *,
    validator: Callable[[Path], bool] | None = None,
) -> bool:
    """Copy a valid legacy cache entry into the versioned cache once."""
    source = Path(source)
    destination = Path(destination)
    if destination.exists() or not source.is_file():
        return destination.exists()
    if validator is not None and not validator(source):
        return False
    with atomic_output_path(destination) as temporary:
        shutil.copyfile(source, temporary)
    return True
