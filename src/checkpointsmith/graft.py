"""The graft operation (R-12, R-36): a donor's bytes in place of the same tensors of the base.

Everything is decided from headers and hashes before the output exists: the pattern selects the
same names on both sides, in the asserted count, with the same dtype, shape and byte length, and,
where the step records them, every grafted tensor's bytes have the recorded sha256 (ADR-0007).
"""

import hashlib
import re
from collections.abc import Callable

from checkpointsmith.errors import Failure
from checkpointsmith.layout import Checkpoint, Provider, TensorBytes
from checkpointsmith.recipe import Step


def _sample(names: set[str]) -> str:
    shown = sorted(names)[:3]
    return ", ".join(repr(n) for n in shown) + (f" and {len(names) - len(shown)} more" if len(names) > 3 else "")


def plan(
    step: Step, into: Checkpoint, donor: Checkpoint, replaced: dict[str, Provider], log: Callable[[str], None]
) -> None:
    """Check the step and set, in `replaced`, the donor's bytes for every tensor it grafts."""
    where = step.where
    pattern = re.compile(step.params["pattern"])
    names = [name for name in into.names() if pattern.fullmatch(name)]
    if len(names) != step.params["count"]:
        raise Failure(
            f"{where}.count: the pattern selects {len(names)} tensor(s) of {into.what}, "
            f"the step asserts {step.params['count']}"
        )
    theirs = {name for name in donor.names() if pattern.fullmatch(name)}
    if theirs != set(names):
        missing, extra = set(names) - theirs, theirs - set(names)
        detail = []
        if missing:
            detail.append(f"{len(missing)} missing from {donor.what} ({_sample(missing)})")
        if extra:
            detail.append(f"{len(extra)} only in {donor.what} ({_sample(extra)})")
        raise Failure(f"{where}.pattern: selects different tensors on the two sides: {'; '.join(detail)}")

    expected = step.params.get("sha256")
    if expected is not None and set(expected) != set(names):
        differ = set(expected) ^ set(names)
        raise Failure(f"{where}.sha256: must name exactly the grafted tensors; differs in {_sample(differ)}")

    for name in names:
        _, mine = into.locate(name)
        path, other = donor.locate(name)
        if (mine.dtype, mine.shape, mine.nbytes) != (other.dtype, other.shape, other.nbytes):
            raise Failure(
                f"{where}: tensor {name!r} is {mine.dtype} {list(mine.shape)} in {into.what}, "
                f"{other.dtype} {list(other.shape)} in {donor.what}"
            )
        provider = TensorBytes(donor.shard(path), name, step.number)
        if expected is not None:
            digest = hashlib.sha256()
            for chunk in provider.chunks():
                digest.update(chunk)
            if digest.hexdigest() != expected[name]:
                origin = step.params["origin"]
                raise Failure(
                    f'{where}.sha256."{name}": {donor.what} holds sha256 {digest.hexdigest()}, the recorded '
                    f"{origin['repo']}@{origin['revision']} tensor has {expected[name]}"
                )
        replaced[name] = provider
    checked = f", {len(names)} matching their recorded sha256" if expected is not None else ""
    log(f"{where} graft: {len(names)} tensor(s) from {donor.what} into {into.what}{checked}")
