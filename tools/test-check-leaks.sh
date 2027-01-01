#!/usr/bin/env bash
# Puts bad files and bad words in a temporary repository and expects tools/check-leaks.sh to refuse each of them.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
unset GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE CLING_PRIVATE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/repo"
cd "$tmp/repo"
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.org GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.org
git init -q -b main
public=$(sed -n 's/^public=\([^ ]*\).*/\1/p' "$here/check-leaks.sh") # the one address that may be written
owner=${public#*/}
owner=${owner%/*}
printf 'xylophone\n\nZebra Crossing\n%s\n' "$owner" > "$tmp/words"
export CLING_WORDS=$tmp/words
mkdir tools
cp "$here/check-leaks.sh" "$here/install-hooks.sh" tools/
failed=0 n=0

expect() { # yes or no, what for, and what to run
    local want=$1 what=$2 got=yes
    shift 2
    "$@" > "$tmp/out" 2>&1 || got=no
    n=$((n + 1))
    if [ "$got" != "$want" ] || grep -qi -e xylophone -e zebra "$tmp/out"; then
        echo "FAILED: $what: wanted $want, got $got (or it printed the word)" >&2
        sed 's/^/    /' "$tmp/out" >&2
        failed=1
    fi
}
one() { # yes or no, a path, and what to write in it (as for printf)
    mkdir -p "$(dirname "$2")"
    # shellcheck disable=SC2059
    printf "$3" > "$2"
    git add -f -- "$2"
    expect "$1" "$2" tools/check-leaks.sh
    git rm -q -f --cached -- "$2"
    rm -f -- "$2"
}

git add tools
expect yes "clean files" tools/check-leaks.sh
one yes notes.md 'Grüße, ▁ and 5 xylo phones\n'
one no notes.md 'line\nplayed the XyloPhone\n'
one no notes.md 'at the zebra crossing\n'
one yes notes.md "git clone https://$public && cd x\n'https://$public'\nhttps://$public"
one no notes.md "https://$public by $owner\n"
one no notes.md "https://github.com/$owner/another\n"
one no notes.md "https://$public-more\n"
one no src/xylophone.rs 'fn main() {}\n'
one no a.wav 'text\n'
one no A.WAV 'text\n'
one no model.safetensors 'text\n'
one no sound.txt 'RIFF\044\000\000\000WAVEfmt '
one no numbers 'x\223NUMPY\001'
one yes assets/png/a.png '\211PNG\r\n\032\n\000\001'
one no assets/png/a.png '\211PNG\r\n\032\n\000 xylophone'
one no assets/png/a.png 'RIFF\044\000\000\000WAVEfmt '
one no assets/a.png '\211PNG\r\n\032\n\000\001'
one no private.toml '[models]\n'
one no context/priv/README.md 'x\n'
one no 'vendor/with space/x.c' 'int x;\n'
head -c 500001 /dev/zero | tr '\0' 'a' > big.txt
git add big.txt
expect no "a big file" tools/check-leaks.sh
git rm -q -f --cached big.txt

# through the hooks
expect yes "installing hooks" tools/install-hooks.sh
git add tools
expect yes "a clean commit" git commit -q -m "First"
echo xylophone > b.txt
git add b.txt
expect no "a commit with a bad word" git commit -q -m "Second"
expect no "a commit with a bad file, by way of -a" git commit -q -a -m "Second"
echo fine > b.txt
git add b.txt
expect no "a bad message" git commit -q -m "Second, for the xylophone"
expect yes "a good message" git commit -q -m "Second"
expect yes "a clean history" tools/check-leaks.sh --history

# things that were there once
echo xylophone > c.txt
git add c.txt
git commit -q --no-verify -m "Third"
git rm -q c.txt
git commit -q -m "Fourth" 2> /dev/null
expect yes "the index after that" tools/check-leaks.sh
expect no "a word in an older commit" tools/check-leaks.sh --history
git reset -q --hard HEAD~2
git reflog expire --expire=now --all
git commit -q --no-verify --allow-empty -m "On the Zebra crossing"
expect no "a word in an older message" tools/check-leaks.sh --history
git reset -q --hard HEAD~1
git branch xylophone
expect no "a word in a branch's name" tools/check-leaks.sh --history
git branch -q -D xylophone

# without a list it does the rest, and says so
export CLING_WORDS=$tmp/none
one yes notes.md 'xylophone\n'
echo hello > a.wav
git add -f a.wav
expect no "a sound, without a list" tools/check-leaks.sh
grep -q "no list of private words" "$tmp/out" || { echo "FAILED: it didn't say that it had no list" >&2; failed=1; }

[ "$failed" = 0 ] && echo "check-leaks: all $n checks right"
exit "$failed"
