import json
from urllib.request import Request, urlopen

model = input("Local model ID from the list above: ").strip()
payload = {"model": model, "stream": False, "max_tokens": 32,
           "messages": [{"role": "user", "content": "What is a queue?"}]}
request = Request("http://127.0.0.1:11434/v1/chat/completions",
                  data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=120) as response:
    result = json.load(response)
print(result["model"], result["choices"][0]["message"]["content"])
