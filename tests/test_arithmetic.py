"""R-1: the operations use only the host-independent arithmetic of ADR-0004, and no clock or random state.

The scan reads the source, not the running code: NumPy is imported only as `np`, every `np.<name>`
must be on the allowlist below, no array method outside it may be called, and neither `@`, `sum()`,
a power with a non-integer exponent nor a clock or random module may appear. A new operation
module joins OPERATIONS; a new NumPy call joins the allowlist only if ADR-0004 allows it.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "checkpointsmith"
# Modules that compute a written value or decide one with NumPy.
OPERATIONS = ["experts.py", "graft.py", "lora.py", "quantizers.py"]
# Modules on the path from the recipe to the written output.
BUILD_PATH = [*OPERATIONS, "build.py", "cache.py", "documents.py", "layout.py", "lock.py", "shards.py", "writer.py"]

ALLOWED_NUMPY = {
    # dtypes and the array type, for construction, casts and annotations
    "float32",
    "float64",
    "int32",
    "int64",
    "ndarray",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    # construction from bytes or zeros, and the floating-point error settings
    "empty",
    "errstate",
    "frombuffer",
    "zeros",
    # element-wise arithmetic and selection, and the one reduction: the maximum of non-negative values
    "abs",
    "max",
    "maximum",
    "minimum",
    "sqrt",
    "where",
}
ALLOWED_METHODS = {"astype", "copy", "max", "reshape", "tobytes", "view"}
ARRAY_METHODS = {name for name in dir(np.ndarray) if not name.startswith("_")}
CLOCK_AND_RANDOM = {"datetime", "random", "secrets", "time", "uuid"}
# math and statistics bring exp, log, fsum and the like, which ADR-0004 excludes from operations
FORBIDDEN_IN_OPERATIONS = CLOCK_AND_RANDOM | {"math", "statistics"}


def findings(source: str, numpy: bool = True) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            forbidden = FORBIDDEN_IN_OPERATIONS if numpy else CLOCK_AND_RANDOM
            found += [f"imports {name}" for name in names if name.split(".")[0] in forbidden]
        if not numpy:
            continue
        # the allowlist below reads `np.<name>`: NumPy reached under any other name would pass it unseen
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "numpy":
            found.append(f"from {node.module} import")
        elif isinstance(node, ast.Import):
            found += [
                f"import {alias.name} as {alias.asname}"
                for alias in node.names
                if alias.name.split(".")[0] == "numpy" and (alias.name, alias.asname) != ("numpy", "np")
            ]
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np":
            if node.attr not in ALLOWED_NUMPY:
                found.append(f"np.{node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = node.func.attr
            is_np = isinstance(node.func.value, ast.Name) and node.func.value.id == "np"
            if not is_np and name in ARRAY_METHODS and name not in ALLOWED_METHODS:
                found.append(f".{name}()")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("pow", "sum"):
            found.append(f"{node.func.id}()")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            found.append("@")
        elif isinstance(node, ast.BinOp | ast.AugAssign) and isinstance(node.op, ast.Pow):
            # ADR-0004 excludes non-integer powers; an integer literal exponent is repeated multiplication
            exponent = node.right if isinstance(node, ast.BinOp) else node.value
            if not (isinstance(exponent, ast.Constant) and type(exponent.value) is int):
                found.append("**")
    return found


@pytest.mark.parametrize("module", OPERATIONS)
def test_an_operation_uses_only_the_arithmetic_adr_0004_allows(module: str) -> None:
    assert findings((PACKAGE / module).read_text()) == []


def test_every_module_that_imports_numpy_is_scanned() -> None:
    importers = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            names += [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(name.split(".")[0] == "numpy" for name in names):
                importers.append(path.relative_to(PACKAGE).as_posix())
                break
    assert importers
    assert sorted(set(importers) - set(OPERATIONS)) == []


@pytest.mark.parametrize("module", BUILD_PATH)
def test_the_build_path_reads_no_clock_and_no_random_state(module: str) -> None:
    assert findings((PACKAGE / module).read_text(), numpy=False) == []


def test_the_scan_finds_what_adr_0004_excludes() -> None:
    source = """
import time
import numpy as np
x = np.dot(a, b) + a @ b + np.sum(a) + a.sum() + a.mean(axis=0) + sum(a) + np.exp(a) + a.cumsum()
y = np.einsum("ij,jk", a, b) + np.linalg.norm(a)
"""
    assert sorted(findings(source)) == sorted(
        ["imports time", "np.dot", "@", "np.sum", ".sum()", ".mean()", "sum()", "np.exp", ".cumsum()"]
        + ["np.einsum", "np.linalg"]
    )


def test_the_scan_finds_numpy_under_another_name_and_non_integer_powers() -> None:
    source = """
import numpy
import numpy as xp
import numpy.linalg
from numpy import exp
x = a ** 0.5 + a ** b + pow(a, 0.5)
x **= 0.5
"""
    assert sorted(findings(source)) == sorted(
        ["import numpy as None", "import numpy as xp", "import numpy.linalg as None", "from numpy import"]
        + ["**", "**", "pow()", "**"]
    )


def test_the_scan_lets_element_wise_arithmetic_pass() -> None:
    source = "import numpy as np\nx = (np.zeros(3, dtype=np.float32) + a * b).astype(np.uint16).view(np.uint8)\n"
    assert findings(source) == []
    assert findings("x = a ** 2\nx **= 3\n") == []
