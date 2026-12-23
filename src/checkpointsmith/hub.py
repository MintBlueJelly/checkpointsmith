"""Access to the Hugging Face Hub, with its failures sorted into the exit codes of ADR-0005.

A download job retries exit 3 and stops on exit 1, so only an answer that names the request as
wrong (repository, revision or file not found) is a failed check; every other failure of the Hub
library or the network below it is an environment error, whatever exception type it arrives as.
"""

import hashlib
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from huggingface_hub import HfApi, constants
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.utils import disable_progress_bars

from checkpointsmith.errors import EnvironmentFailure, Failure

# The Hub's default branch; its API exposes no other.
DEFAULT_BRANCH = "main"
CHUNK = 8 * 1024 * 1024


@dataclass(frozen=True)
class RemoteFile:
    """A file at a revision: its size, and its sha256 where the Hub stores it (LFS files), else None."""

    path: str
    size: int
    sha256: str | None


class Hub(Protocol):
    def files(self, repo: str, revision: str, paths: list[str]) -> dict[str, RemoteFile]:
        """The files among `paths` that exist at `revision`; a missing path is absent from the result."""
        ...

    def sha256(self, repo: str, revision: str, path: str) -> str:
        """Download one file at `revision` and return its sha256."""
        ...

    def published(self, repo: str, revision: str) -> bool:
        """Whether `revision` is in the history of the default branch or of a tag."""
        ...

    def download(self, repo: str, revision: str, path: str, cache: Path, force: bool) -> None:
        """Fetch one file at `revision` into the Hugging Face hub cache `cache`, again with `force`."""
        ...


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _sorted_failures(repo: str, revision: str) -> Iterator[None]:
    try:
        yield
    except Failure:
        raise
    except GatedRepoError:
        raise EnvironmentFailure(f"{repo}: gated repository; accept its terms and set HF_TOKEN") from None
    except LocalEntryNotFoundError as error:
        # raised by a download that could not reach the Hub; checked before its base class below
        raise EnvironmentFailure(f"{repo}@{revision}: Hub not reachable ({error.__class__.__name__})") from None
    except RepositoryNotFoundError:
        raise Failure(f"{repo}: repository not found, or not visible without a token") from None
    except RevisionNotFoundError:
        raise Failure(f"{repo}: revision {revision} not found") from None
    except EntryNotFoundError as error:
        raise Failure(f"{repo}@{revision}: file not found ({error})") from None
    except Exception as error:
        raise EnvironmentFailure(f"{repo}: Hub request failed ({error.__class__.__name__}: {error})") from None


class HubClient:
    """The real Hub, through huggingface_hub; `endpoint` defaults to the library's (HF_ENDPOINT)."""

    def __init__(self, endpoint: str | None = None) -> None:
        self.api = HfApi(endpoint=endpoint)
        # hf-xet buffers gigabytes of a large file in memory, which would break the bound `build` keeps (C-3)
        if "HF_HUB_DISABLE_XET" not in os.environ:
            constants.HF_HUB_DISABLE_XET = True
        disable_progress_bars()  # a bar per file is noise on stderr; build logs each fetch as a line

    def files(self, repo: str, revision: str, paths: list[str]) -> dict[str, RemoteFile]:
        with _sorted_failures(repo, revision):
            infos = self.api.get_paths_info(repo, paths, revision=revision, repo_type="model")
        result = {}
        for info in infos:
            if not hasattr(info, "blob_id"):  # a folder
                continue
            lfs = getattr(info, "lfs", None)
            result[info.path] = RemoteFile(info.path, info.size, lfs.sha256 if lfs else None)
        return result

    def sha256(self, repo: str, revision: str, path: str) -> str:
        with tempfile.TemporaryDirectory(prefix="checkpointsmith-pin-") as tmp, _sorted_failures(repo, revision):
            local = self.api.hf_hub_download(repo, path, revision=revision, repo_type="model", cache_dir=tmp)
            return file_sha256(Path(local))

    def download(self, repo: str, revision: str, path: str, cache: Path, force: bool) -> None:
        with _sorted_failures(repo, revision):
            self.api.hf_hub_download(
                repo, path, revision=revision, repo_type="model", cache_dir=cache, force_download=force
            )

    def published(self, repo: str, revision: str) -> bool:
        with _sorted_failures(repo, revision):
            refs = self.api.list_repo_refs(repo, repo_type="model")
            if any(tag.target_commit == revision for tag in refs.tags):
                return True
            names = [branch.name for branch in refs.branches if branch.name == DEFAULT_BRANCH]
            names += [tag.name for tag in refs.tags]
            return any(revision in self._history(repo, name) for name in names)

    def _history(self, repo: str, ref: str) -> list[str]:
        return [commit.commit_id for commit in self.api.list_repo_commits(repo, revision=ref, repo_type="model")]
