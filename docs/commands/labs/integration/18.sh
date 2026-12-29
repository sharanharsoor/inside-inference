export ISSUE_NUMBER=12345
gh issue view "$ISSUE_NUMBER" --repo vllm-project/semantic-router \
  --json title,state,labels,assignees,url
