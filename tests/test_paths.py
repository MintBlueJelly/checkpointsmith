"""R-10: the path rule of ADR-0003 § Paths."""

from pathlib import Path

import pytest

from checkpointsmith.errors import MalformedInput, UsageError
from checkpointsmith.paths import check_relative, resolve_under


@pytest.mark.parametrize("path", ["config.json", "peft/adapter_model.safetensors", "a/b/c.json", "..x", "x.."])
def test_accepts_a_relative_normalised_path(path: str) -> None:
    assert check_relative(path, "f") == path


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("", "non-empty"),
        (None, "non-empty"),
        (7, "non-empty"),
        ("/etc/passwd", "absolute"),
        ("../x", "'..' component"),
        ("a/../../x", "'..' component"),
        ("a/..", "'..' component"),
        ("./x", "'.' component"),
        ("a//b", "empty component"),
        ("a/", "empty component"),
        ("a\\b", "backslash"),
        ("..\\x", "backslash"),
        ("a\nb", "control character"),
        ("a\x00b", "control character"),
        ("a\x7fb", "control character"),
        ("a\x85b", "control character"),
    ],
)
def test_refuses_a_path_outside_the_rule(path: object, reason: str) -> None:
    with pytest.raises(MalformedInput, match="field") as error:
        check_relative(path, "field")
    assert reason in str(error.value)


def test_resolves_a_path_under_its_root(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    assert resolve_under(tmp_path, "a/b", "f") == tmp_path.resolve() / "a" / "b"


def test_refuses_a_path_a_symbolic_link_leads_out_of_its_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside").mkdir()
    (root / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(MalformedInput, match="resolves outside its root"):
        resolve_under(root, "link/x", "f")


def test_resolve_under_applies_the_path_rule_first(tmp_path: Path) -> None:
    with pytest.raises(MalformedInput, match="'..' component"):
        resolve_under(tmp_path, "../x", "f")


def test_refuses_a_path_through_a_link_loop(tmp_path: Path) -> None:
    (tmp_path / "loop").symlink_to("loop")
    with pytest.raises(MalformedInput, match="^f: path 'loop/x' resolves through a symbolic link loop$"):
        resolve_under(tmp_path, "loop/x", "f")


def test_a_root_through_a_link_loop_is_a_usage_error(tmp_path: Path) -> None:
    (tmp_path / "loop").symlink_to("loop")
    with pytest.raises(UsageError, match="resolves through a symbolic link loop"):
        resolve_under(tmp_path / "loop", "x", "f")
