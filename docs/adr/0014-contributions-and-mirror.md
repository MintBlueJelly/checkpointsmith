# ADR-0014: Contributions and the public mirror

**Status:** Accepted
**Date:** 2026-12-22

## Context

The repository lives on the author's forge, where CI runs the publication screen on every pull
request and every push to `main`, with generic patterns in the repository and the private word list
in a CI secret; the screen fails without the secret. C-9 adds that before every push to the public
mirror, the pushed history is screened with the private list too, and C-10 names the mirror:
`github.com/MintBlueJelly/checkpointsmith`. Pull requests from forks receive no secrets, and a
pull request's workflow, the screen script included, comes from its branch, so a branch can print
the list; only maintainers push branches of the repository. GitHub runs none of the forge's
workflows.

Gitea 28.3.0's push mirror, checked in its source, pushes `+refs/heads/*` and `+refs/tags/*`
with `--mirror` on every commit or on an interval, without a branch filter: every branch would leave
the moment it reaches the forge, before CI has screened it, and every tag with it.

## Options considered

For outside contributions:

- **Changes land only through the forge:** a fork pull request's screen fails closed; a maintainer
  pushes it as a branch of the repository, where the private screen runs. One maintainer step per
  outside contribution.
- **A screen job on `pull_request_target`:** workflow, script and secret come from the base
  branch; more CI configuration, and whether the forge honours the trigger needs a probe.
- **Hashed patterns in the repository:** every CI could screen without a secret, but short words
  such as host names can be recovered from their hashes by trying candidates.

For feeding the mirror:

- **Gitea's push mirror:** automatic; pushes every branch and tag unscreened.
- **A script the author runs after each release:** screens, then pushes named refs; one manual step
  per release.
- **A CI job on the forge:** runs after the job that screened the commit, on `main` and on release
  tags only, and pushes named refs; needs a push credential for the mirror as a CI secret.

## Decision

- Every change reaches `main` through a forge pull request from a branch of the repository, which
  only maintainers push. A fork pull request's screen fails for want of the secret; a maintainer
  reviews its whole diff, workflow and scripts included, and then re-pushes it as a repository
  branch. That review is what keeps the private list secret.
- **The mirror is fed by CI jobs on the forge,** in a run on `main`, started by a push or by a
  dispatch: `main` once the `check` job has passed, and a release's tag, made by Releasaurus or by
  hand ([ADR-0013](0013-image-and-release.md)), once the image has passed its smoke test and carries
  its version tag. A run on any other ref feeds nothing. A job pushes exactly the commit its run is
  for, by hash and explicit refspec (`<sha>:refs/heads/main`, or `<sha>:refs/tags/vX.Y.Z`), never
  with `--force` or `--mirror`. A tag reaches the mirror as a name on that commit, so no tag object,
  with a message of its own, goes along. Before it pushes, a job:
  - refuses unless `git rev-list --max-parents=0 <sha>` prints exactly one commit, the public root,
    whose hash is the repository variable `MIRROR_ROOT`; without that variable the jobs are skipped.
    So whatever else the forge's repository holds, only the history that starts at that root can
    reach the mirror, through `main` or through a tag;
  - runs the screen with the private list over the history it pushes, that commit's alone, without
    the exemption for the forge's own `Reviewed-on:` trailer, so a merge that carries the forge's
    address fails before the push. Pull requests are therefore merged by a method that writes no
    such trailer.

  The check and the push are steps of their own, each with only the secret it needs. A job is safe
  to repeat: it changes nothing when the mirror's `main` already holds the commit or the tag is on
  it. A tag is never moved, and a rewritten `main` on the forge fails to push instead of overwriting
  the mirror. GitHub's SSH host key is pinned in the script. The push credential is a deploy key for
  the mirror repository alone, held as a CI secret; it has the same exposure to branch code as the
  release credentials ([ADR-0013](0013-image-and-release.md)), and the same guard: only trusted
  people push branches.
- **On GitHub,** `main` is protected so that only the deploy key writes it.
  `.github/workflows/ci.yml` runs lint, the tests and the screen in its explicit generic-only mode,
  the one place that mode is used: in any other CI the screen refuses it, and a missing private list
  fails. That is what an outside pull request sees. Pull requests on GitHub are taken over as forge
  branches after the review above; issues there are open for reports. The forge itself runs only the
  workflows in `.gitea/workflows/`.

## Consequences

- Outside contributors see the generic checks on their own pull request, and the private screen
  runs before anything merges and before anything reaches the mirror.
- Of the forge's refs only `main` and release tags reach the mirror, no other branch or tag and no
  pull-request ref, and neither does the forge's address.
- A commit made on GitHub would make later mirror pushes fail; branch protection prevents it.
- The deploy key is a secret the author creates on GitHub and stores on the forge.
- A detail that the private list gains later stops the mirror for good if the history already holds
  it: the published history cannot be rewritten, so such a pattern needs the author's decision.
