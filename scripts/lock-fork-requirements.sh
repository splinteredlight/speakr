#!/bin/sh
# Regenerate requirements-fork.lock from requirements-fork.txt (the fork's own
# Python dependencies), at the versions upstream's requirements-embeddings.lock
# already pins for any package the two share. Run it after a merge from
# upstream that changed requirements-embeddings.lock, or to move a fork
# dependency:
#
#   scripts/lock-fork-requirements.sh
#   scripts/lock-fork-requirements.sh --upgrade-package anthropic
#
# Same tool, image and options as upstream's scripts/lock-requirements.sh.
set -eu
cd "$(dirname "$0")/.."

UV_VERSION=$(sed -n 's/^UV_VERSION=//p' scripts/lock-requirements.sh)
IMAGE=$(sed -n 's/^IMAGE=//p' scripts/lock-requirements.sh)

docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/w -w /w \
    -e UV_CUSTOM_COMPILE_COMMAND="scripts/lock-fork-requirements.sh" \
    "$IMAGE" sh -euc '
    pip install -q --user "uv=='"$UV_VERSION"'" >/dev/null 2>&1
    /tmp/.local/bin/uv pip compile -q requirements-fork.txt -c requirements-embeddings.lock \
        --universal --python-version 3.11 --generate-hashes \
        -o requirements-fork.lock "$@"
' sh "$@"
