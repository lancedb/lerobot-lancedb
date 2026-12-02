#!/usr/bin/env bash
# Build and check distributions, optionally uploading them to TestPyPI.
set -euo pipefail

usage() {
    echo 'Usage: scripts/release.sh --build-only | --test'
    echo 'Production releases are published by GitHub Actions when a v<version> tag is pushed.'
}

case "${1:-}" in
    --build-only|--test) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -ne 1 ]]; then
    usage >&2
    exit 2
fi

cd "$(dirname "$0")/.."
if [[ "$1" == --test ]]; then
    if [[ -n "$(git status --porcelain)" ]]; then
        echo 'Commit or stash changes before uploading to TestPyPI.' >&2
        exit 1
    fi
    : "${TEST_PYPI_TOKEN:?Set TEST_PYPI_TOKEN before uploading to TestPyPI}"
fi

rm -rf dist/ build/ src/*.egg-info
python -m build
python -m twine check dist/*

if [[ "$1" == --test ]]; then
    TWINE_PASSWORD="$TEST_PYPI_TOKEN" python -m twine upload --non-interactive \
        --username __token__ --repository-url https://test.pypi.org/legacy/ dist/*
fi
