mkdir -p "$PHASE9/contribution"
git clone https://github.com/vllm-project/semantic-router.git "$PHASE9/contribution/semantic-router"
export CONTRIBUTION_REPO="$PHASE9/contribution/semantic-router"
git -C "$CONTRIBUTION_REPO" rev-parse HEAD > "$PHASE9/evidence/contribution-base-sha.txt"
sed -n '1,240p' "$CONTRIBUTION_REPO/CONTRIBUTING.md"
cat "$CONTRIBUTION_REPO/.github/PULL_REQUEST_TEMPLATE.md"
find "$CONTRIBUTION_REPO/.github/ISSUE_TEMPLATE" -type f
