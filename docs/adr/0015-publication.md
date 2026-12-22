# ADR-0015: Publication

**Status:** Accepted
**Date:** 2026-12-22

## Context

C-10 makes the published variant public at
`huggingface.co/MintBlueJelly/Qwen4-35B-A3B-NVFP4-LangFix-MTP-NVFP4` and the repository public at
`github.com/MintBlueJelly/checkpointsmith`, a build from that repository's release and the Hub's
copy both passing `verify`. C-1 asks that a build from the public repository and public sources,
on a machine without a deployment's cache, match the locked hashes; C-4 makes the locked recipe the
reference, without a signature; C-9 keeps environment details and employer material out of the
public repository, its history and the card. A public commit cannot be taken back, and neither can a
download.

## Options considered

- **What goes to the Hub:** the published variant only; also recipe (b)'s output; also an image.
- **Which bytes:** the deployment's copy, or a rebuild from the public repository verified against
  the lock.
- **When the checkpoint goes to the Hub:** before the measurements, without its card, so the results
  name a revision that a reader can download; or after them, with the card, so the results can only
  name a commit of this repository ([ADR-0012](0012-model-card.md)).
- **The repository's history:** any history whose every commit passes the private screen; or one
  root commit, against which the mirror can check each commit it is given.
- **Going public on the Hub:** at once, or a private repository first, checked, then made public.

## Decision

- **The Hub repository** holds exactly the published variant's output files and `README.md`, the
  card ([ADR-0012](0012-model-card.md)). Recipe (b)'s output and an image are not published; the
  checkpoint is not signed.
- **The bytes** come from a build of the release tag from a fresh clone of the GitHub repository,
  with a new, empty download cache, verified against the lock before the upload.
- **The measurements** ([ADR-0011](0011-standard-evaluation.md)) run from a checkout of that
  release or of an earlier release in its history; results of any other checkout make the card a draft
  ([ADR-0012](0012-model-card.md)). The variant is uploaded to its private Hub repository, without a
  card, before them, and its results name that revision. The card, rendered from the release and
  screened with the private list, is added as a later revision that changes no other file.
- **Every Hub revision is checked before anyone relies on it:** a plain download into a new directory
  passes `verify`, and its file list is the outputs, plus `README.md` where the revision has the
  card.
- **The public history** starts at one root commit, `MIRROR_ROOT`, and every published commit has
  passed the screen with the private list. The mirror refuses a commit that does not descend from
  that root alone ([ADR-0014](0014-contributions-and-mirror.md)): one comparison decides whether a
  commit belongs to the public history, whatever other refs the forge's repository has. The
  changelog starts with the first public release, `v1.0.0`, whose tag may be on any commit of that
  history ([ADR-0013](0013-image-and-release.md)).
- **Private until checked.** The GitHub repository and the Hub repository are created private and
  stay so until the release's rebuild and the Hub's copy verify and the author has read the card on
  the Hub.
- **The author's go:** a release, the first push to a new mirror, each upload and each change of
  visibility wait for it; later mirror pushes follow merges the author has agreed to.
- **A site downloads instead of building:** it fetches the Hub repository at a pinned revision, card
  included, and checks it with `checkpointsmith verify` against the recipe of the release that
  published it ([ADR-0006](0006-output-files-and-layout.md) accepts the card).

## Consequences

- The mirror cannot be force-updated by the forge: a rewritten `main` fails to push.
- A deployment's own copy needs no upload: identical hashes make it the published bytes.
- The card names the revision that was measured, not its own; a site pins the later one, which
  `verify` accepts with its card.
- A later change to the published files is a new Hub revision; the card names the recipe and
  release that built it.
