#!/bin/sh
# Has git run tools/check-leaks.sh on every commit and its message.
set -eu
cd "$(git rev-parse --show-toplevel)"
hooks=$(git rev-parse --git-path hooks)
mkdir -p "$hooks"
for hook in pre-commit commit-msg; do
    if [ -e "$hooks/$hook" ] && ! grep -q check-leaks "$hooks/$hook"; then
        echo "there is another $hook hook already: add tools/check-leaks.sh to it by hand" >&2
        exit 1
    fi
done
printf '#!/bin/sh\nexec tools/check-leaks.sh\n' > "$hooks/pre-commit"
# shellcheck disable=SC2016 # "$1" is for the hook
printf '#!/bin/sh\nexec tools/check-leaks.sh --message "$1"\n' > "$hooks/commit-msg"
chmod +x "$hooks/pre-commit" "$hooks/commit-msg"
echo "hooks installed"
