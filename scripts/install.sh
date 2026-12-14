#!/bin/sh
# The installer (the last missing upstream packaging item): install the release tarball's binary and data assets.
#
#   scripts/install.sh [PREFIX]        (default /usr/local)
#
# Uses the newest dist/strata-*-linux.tar.gz; when there is none it builds one with scripts/package.sh (needs cargo).
# The assets land in $PREFIX/share/strata/data, so `strata serve --mtp-draft-vocab $PREFIX/share/strata/data/draft_vocab.bin`
# works out of the box.
set -eu
cd "$(dirname "$0")/.."
prefix=${1:-/usr/local}
# PREFIX is installed into with `install -D`, which creates parents: refuse a relative or escaping path rather than
# writing somewhere the caller did not mean (an empty PREFIX would install under /bin).
case "$prefix" in
    /*) ;;
    *)
        echo "install: PREFIX must be an absolute path (got '$prefix')" >&2
        exit 2
        ;;
esac
case "$prefix" in
    / | */../* | */..)
        echo "install: refusing PREFIX '$prefix'" >&2
        exit 2
        ;;
esac
tarball=$(ls -t dist/strata-*-linux.tar.gz 2>/dev/null | head -1)
if [ -z "${tarball}" ]; then
    echo "no release tarball in dist/: building one ..."
    scripts/package.sh >/dev/null
    tarball=$(ls -t dist/strata-*-linux.tar.gz 2>/dev/null | head -1)
fi
[ -n "${tarball}" ] || { echo "install: scripts/package.sh produced no tarball" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar -xzf "$tarball" -C "$tmp"
[ -d "$tmp" ] || { echo "install: the temporary directory vanished" >&2; exit 1; }
dir=$(ls -d "$tmp"/strata-* 2>/dev/null || true)
case "$dir" in
    '' | *'
'*)
        echo "install: $tarball must hold exactly one strata-* directory (found '$dir')" >&2
        exit 1
        ;;
esac
[ -d "$dir" ] || { echo "install: '$dir' is not a directory" >&2; exit 1; }
# the tarball carries its own sums: a truncated or edited file is refused before anything is installed
(cd "$dir" && sha256sum -c --quiet SHA256SUMS)
install -Dm755 "$dir/strata" "$prefix/bin/strata"
install -d "$prefix/share/strata/data"
install -m644 "$dir"/data/*.bin "$dir/data/README.md" "$prefix/share/strata/data/"
install -m644 "$dir/LICENSE" "$dir/THIRD_PARTY_NOTICES.md" "$prefix/share/strata/"
install -m644 "$dir/RELEASE.md" "$prefix/share/strata/"
echo "installed $prefix/bin/strata"
echo "installed the data assets in $prefix/share/strata/data (draft_vocab*.bin, expert-profile*.bin)"
echo "example: $prefix/bin/strata serve --model model.gguf --mtp-draft-vocab $prefix/share/strata/data/draft_vocab.bin"
