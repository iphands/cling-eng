#!/usr/bin/env bash
# Looks for things that must never be in this public repository. See context/testing.md.
#
#   tools/check-leaks.sh                  what would be committed now (the index)
#   tools/check-leaks.sh --history        every file and message of every commit, and the names of branches and tags
#   tools/check-leaks.sh --message FILE   a commit message
#
# Private words come from $CLING_WORDS, or the file that private.toml names under [leaks], or context/priv/words.txt.
# It never prints a word it found, only where: what it prints may end up in public itself.
set -euo pipefail
export LC_ALL=C.UTF-8
cd "$(git rev-parse --show-toplevel)"

most=500000 # bytes in a file
public=github.com/iphands/cling-eng # this repository's own address may be written, in just this form, whatever the list says
bad=0
say() { echo "check-leaks: $*" >&2; }
refuse() { say "REFUSED: $*"; bad=1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# ---- the words ----
words=${CLING_WORDS:-}
if [ -z "$words" ]; then
    settings=${CLING_PRIVATE:-private.toml}
    if [ -f "$settings" ]; then
        words=$(sed -n '/^\[leaks\]/,/^\[/s/^ *words *= *"\([^"]*\)".*/\1/p' "$settings" | head -n 1)
    fi
    words=${words:-context/priv/words.txt}
fi
if [ -f "$words" ]; then
    # an empty line would match everything
    grep -v '^[[:space:]]*$' "$words" > "$tmp/words" || true
fi
[ -s "$tmp/words" ] || { rm -f "$tmp/words"; say "no list of private words: checked the rest without it"; }

# which lines of a file have a private word in them; nothing if none has
lines() {
    [ -f "$tmp/words" ] || return 0
    { sed "s#${public//./\\.}\([^[:alnum:]_-]\|\$\)#\1#g" -- "$1" | grep -a -n -i -F -f "$tmp/words" || true; } | cut -d: -f1 | head -n 5 | paste -sd ' '
}
private_text() { # what is it, and the text
    printf '%s\n' "$2" > "$tmp/text"
    [ -z "$(lines "$tmp/text")" ]
}

# ---- one file ----
check_file() { # its contents' number in git, and its path
    local id=$1 path=$2 name=$2 size found
    if ! private_text name "$path"; then
        refuse "a file name has a private word in it (contents: $id)"
        name="contents $id"
    fi
    case "$path" in
        context/priv/* | private.toml | private/* | vendor/* | models/* | golden/*) refuse "$name is private and must not be tracked" ;;
    esac
    case "${path,,}" in
        *.m4a | *.mp3 | *.mp4 | *.aac | *.wav | *.flac | *.ogg | *.opus | *.pcm | *.raw | *.f32 | *.s16 | *.s16le | *.f32le)
            refuse "$name: sound" ;;
        *.npz | *.npy | *.safetensors | *.gguf | *.bin | *.pt | *.pth | *.onnx | *.pkl | *.zip | *.gz | *.xz | *.zst | *.tar | *.db | *.sqlite)
            refuse "$name: weights, numbers or an archive" ;;
    esac
    size=$(git cat-file -s "$id")
    if [ "$size" -gt "$most" ]; then
        refuse "$name: $size bytes, more than $most"
        return
    fi
    git cat-file blob "$id" > "$tmp/file"
    # Sound, weights and archives have a zero or something that isn't UTF-8 in their first bytes. Nothing here needs to.
    # The logo's pictures are the exception: real PNGs, in their own folder.
    if [[ $path == assets/png/*.png ]] && [ "$(head -c 8 "$tmp/file" | od -An -tx1 | tr -d ' \n')" = 89504e470d0a1a0a ]; then
        :
    elif ! iconv -f UTF-8 -t UTF-8 < "$tmp/file" > /dev/null 2>&1 || [ "$(tr -d '\000' < "$tmp/file" | wc -c)" != "$size" ]; then
        refuse "$name: not plain text"
    fi
    found=$(lines "$tmp/file")
    if [ -n "$found" ]; then refuse "$name: private word in line $found"; fi
}

case "${1:-}" in
    "")
        n=0
        while IFS= read -r -d '' entry; do
            path=${entry#*$'\t'}
            read -r mode id _ <<< "${entry%%$'\t'*}"
            if [ "$mode" = 160000 ]; then refuse "a submodule"; continue; fi
            check_file "$id" "$path"
            n=$((n + 1))
        done < <(git ls-files -s -z)
        say "$n files looked at"
        ;;
    --message)
        # git adds lines that begin with # and leaves them out again
        { grep -v '^#' -- "$2" || true; } > "$tmp/message"
        found=$(lines "$tmp/message")
        if [ -n "$found" ]; then refuse "the commit message has a private word in line $found"; fi
        ;;
    --history)
        n=0
        while read -r id path; do
            if [ "$(git cat-file -t "$id")" != blob ]; then continue; fi
            check_file "$id" "$path"
            n=$((n + 1))
        done < <(git -c core.quotePath=false rev-list --all --objects --filter=object:type=blob --filter-provided-objects)
        m=0
        while read -r id; do
            git log -1 --format='%B' "$id" > "$tmp/message"
            if [ -n "$(lines "$tmp/message")" ]; then refuse "the message of commit $id has a private word in it"; fi
            m=$((m + 1))
        done < <(git rev-list --all)
        while read -r id name; do
            if ! private_text ref "$name"; then refuse "the name of a branch or tag has a private word in it (at $id)"; fi
        done < <(git for-each-ref --format='%(objectname:short) %(refname:short)')
        say "$n files and $m messages looked at"
        ;;
    *)
        say "unknown: $1"
        exit 2
        ;;
esac
exit "$bad"
