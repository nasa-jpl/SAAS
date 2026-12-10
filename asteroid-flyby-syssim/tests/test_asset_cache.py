"""Atomic asset publication and legacy cache migration contracts."""

from asteroid_flyby_syssim import cache


def test_atomic_output_path_publishes_only_completed_file(tmp_path):
    destination = tmp_path / "asset.bin"

    with cache.atomic_output_path(destination) as temporary:
        temporary.write_bytes(b"complete")
        assert not destination.exists()

    assert destination.read_bytes() == b"complete"


def test_legacy_cache_migration_respects_validator(tmp_path):
    source = tmp_path / "legacy.bin"
    destination = tmp_path / "versioned" / "asset.bin"
    source.write_bytes(b"valid")

    assert not cache.migrate_legacy_file(
        source, destination, validator=lambda path: False
    )
    assert not destination.exists()
    assert cache.migrate_legacy_file(
        source, destination, validator=lambda path: path.read_bytes() == b"valid"
    )
    assert destination.read_bytes() == b"valid"
