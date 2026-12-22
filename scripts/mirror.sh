#!/usr/bin/env bash
# The mirror jobs of .gitea/workflows/ci.yml (docs/adr/0014-contributions-and-mirror.md). Both commands take the full
# hash of the commit to mirror, so what is checked is what is pushed.
#
# Usage: scripts/mirror.sh check SHA
#        scripts/mirror.sh push SHA main|vX.Y.Z
#
#   check  refuses unless SHA is a commit whose only root commit is $MIRROR_ROOT, then screens SHA's history with the
#          private list in $PUBLICATION_SCREEN_PATTERNS; what other branches and tags hold does not count
#   push   pushes SHA to the mirror's branch main, or as the tag, with the deploy key in $MIRROR_DEPLOY_KEY. Never
#          forced: a main that does not lead to SHA and a tag on another commit are refused. Safe to repeat: a mirror
#          whose main already holds SHA, or whose tag is on it, is left as it is
#
# Exit code: 0 done, 1 refused or failed. The key and the list are never printed.
set -euo pipefail
# A push sends the objects themselves, so they are what is checked, whatever refs/replace/ holds in this clone
export GIT_NO_REPLACE_OBJECTS=1
cd "$(dirname "$0")/.."
# GitHub's SSH on port 443: a CI runner may be let out on the web's ports only
mirror=ssh://git@ssh.github.com:443/MintBlueJelly/checkpointsmith.git
# https://api.github.com/meta lists it
host_key='[ssh.github.com]:443 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl'
fail() { echo "::error::mirror: $*"; exit 1; }

usage="usage: scripts/mirror.sh check SHA | push SHA main|vX.Y.Z"
command=${1:-} sha=${2:-}
[[ $sha =~ ^[0-9a-f]{40}$ ]] || fail "$usage"
[ "$(git rev-parse --verify --quiet "$sha^{commit}")" = "$sha" ] || fail "$sha is no commit of this checkout"

case $command in
check)
  [ $# = 2 ] || fail "$usage"
  [[ ${MIRROR_ROOT:-} =~ ^[0-9a-f]{40}$ ]] || fail "MIRROR_ROOT is not a full commit hash"
  # The whole output is compared, so a history with a second root fails too
  [ "$(git rev-list --max-parents=0 "$sha")" = "$MIRROR_ROOT" ] || fail "$sha does not descend from MIRROR_ROOT alone"
  # Outside CI the screen would go on without the list
  [ -n "${PUBLICATION_SCREEN_PATTERNS:-}" ] || fail "PUBLICATION_SCREEN_PATTERNS is empty"
  python3 scripts/publication_screen.py --commit "$sha" || fail "$sha does not pass the publication screen"
  echo "mirror: $sha descends from MIRROR_ROOT alone and passes the screen"
  ;;
push)
  [ $# = 3 ] || fail "$usage"
  name=$3
  if [ "$name" = main ]; then
    ref=refs/heads/main
  elif [[ $name =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    ref=refs/tags/$name
  else
    fail "$usage"
  fi
  [ -n "${MIRROR_DEPLOY_KEY:-}" ] || fail "MIRROR_DEPLOY_KEY is empty"
  dir=$(mktemp -d) # readable by its user only
  trap 'rm -r "$dir"' EXIT
  (umask 077 && printf '%s\n' "$MIRROR_DEPLOY_KEY" >"$dir/key")
  unset MIRROR_DEPLOY_KEY
  echo "$host_key" >"$dir/known_hosts"
  export GIT_SSH_COMMAND="ssh -F none -i '$dir/key' -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile='$dir/known_hosts' -o GlobalKnownHostsFile=/dev/null"

  held=$(git ls-remote "$mirror" "$ref") || fail "cannot read the mirror"
  held=${held%%[[:space:]]*}
  if [ "$held" = "$sha" ]; then
    echo "mirror: $name is on $sha already"
    exit 0
  fi
  if [ -n "$held" ]; then
    [ "$name" = main ] || fail "the mirror's tag $name is on $held, not on $sha"
    # A repeated run of an earlier push finds a main that has moved on
    git fetch --quiet --no-tags "$mirror" "$ref" || fail "cannot read the mirror's main"
    if git merge-base --is-ancestor "$sha" FETCH_HEAD; then
      echo "mirror: main holds $sha already"
      exit 0
    fi
  fi
  # An unforced push: git refuses a branch that is not ahead and a tag that exists, also when either came to the
  # mirror after it was read above. Nothing else goes along: not a tag object on the way to SHA either
  git push --no-follow-tags "$mirror" "$sha:$ref" || fail "the mirror did not take $sha as $name"
  echo "mirror: $name is on $sha"
  ;;
*) fail "$usage" ;;
esac
