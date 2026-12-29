gh auth status
gh api user --jq .login
gh issue list --repo vllm-project/semantic-router --state all \
  --search 'replace with the specific symptom and component'
gh pr list --repo vllm-project/semantic-router --state all \
  --search 'replace with the same specific symptom and component'
