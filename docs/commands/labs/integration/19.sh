git -C "$CONTRIBUTION_REPO" config --local user.name "${CONTRIBUTOR_NAME:?Set your own author name}"
git -C "$CONTRIBUTION_REPO" config --local user.email "${CONTRIBUTOR_EMAIL:?Set your own Git email}"
git -C "$CONTRIBUTION_REPO" switch -c "fix/issue-$ISSUE_NUMBER"
git -C "$CONTRIBUTION_REPO" var GIT_AUTHOR_IDENT
git -C "$CONTRIBUTION_REPO" status --short
