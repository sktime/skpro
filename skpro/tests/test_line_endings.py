"""Test that all Python files in skpro use LF line endings."""

from pathlib import Path


def test_lf_line_endings():
    """Ensure no Python files in skpro contain Windows CRLF line endings."""
    repo_root = Path(__file__).resolve().parents[1]
    crlf_files = []

    for py_file in repo_root.rglob("*.py"):
        if b"\r\n" in py_file.read_bytes():
            crlf_files.append(str(py_file.relative_to(repo_root)))

    assert not crlf_files, (
        f"Found files with CRLF line endings (expected LF): {crlf_files}"
    )
