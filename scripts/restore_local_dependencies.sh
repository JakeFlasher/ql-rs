#!/usr/bin/env bash
set -euo pipefail

# The two high-performance volatility crates are intentionally kept out of the
# main repository.  Restore exact commits rather than floating branch heads.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

restore_repo() {
    local name="$1"
    local url="$2"
    local revision="$3"
    local path="$ROOT/repos/$name"

    if [[ ! -e "$path/.git" ]] && git -C "$ROOT" config -f .gitmodules --get-regexp "^submodule\..*\.path$" 2>/dev/null | grep -q "[[:space:]]$path$"; then
        git -C "$ROOT" submodule update --init --checkout -- "$path"
    elif [[ ! -e "$path" ]]; then
        mkdir -p "$ROOT/repos"
        git clone --no-checkout "$url" "$path"
    fi
    if [[ ! -e "$path/.git" ]]; then
        echo "error: $path exists but is not a git checkout" >&2
        exit 1
    fi
    if [[ -n "$(git -C "$path" status --short --untracked-files=no)" ]]; then
        echo "error: $path has tracked modifications; refusing to overwrite them" >&2
        exit 1
    fi
    if ! git -C "$path" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$path" fetch --depth=1 origin "$revision"
    fi
    git -C "$path" checkout --detach --quiet "$revision"
}

restore_repo "implied-vol" "https://github.com/nakashima-hikaru/implied-vol.git" \
    "c0ecb7c45d144ccebf5b411fef6568030cebd04a"
restore_repo "volsurf" "https://github.com/volsurf-rs/volsurf.git" \
    "d085ab7ab58f90bbf2c8923e36ee1924b2ee0bee"

echo "restored pinned local dependencies under repos/"
