cd "$CONTRIBUTION_REPO"
git diff --stat
git status --short
export CHANGED_FILES='replace with the actual space-separated changed paths'
make impact ENV=cpu CHANGED_FILES="$CHANGED_FILES"
make check CHANGED_FILES="$CHANGED_FILES"
