import pytest

from yetsaduck import upstream


def test_downloaded_files_match_their_checksums():
    manifest = upstream._manifest()
    for section, first_file in (
        ("robot", upstream.robot_scene()),
        ("policy", upstream.policy_file()),
    ):
        for name, sha256 in manifest[section]["files"].items():
            assert upstream._is_valid(first_file.parent / name, sha256)


def test_wrong_content_is_rejected(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"something else")
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        upstream._download(source.as_uri(), tmp_path / "copy.bin", "0" * 64)
    assert not (tmp_path / "copy.bin").exists()
