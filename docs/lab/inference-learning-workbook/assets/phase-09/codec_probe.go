// Exercise one public codec path. Run with go run from each module directory.
package main

import (
	"encoding/json"
	"fmt"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"os"
	"runtime"
)

func main() {
	if len(os.Args) != 2 {
		panic("Include the checkout revision")
	}
	engine := protocolcodec.NewBuiltinEngine()
	rows := []map[string]any{}
	for _, c := range []struct{ name, extra, message string }{
		{"no extension", "", "Blue."},
		{"null", `,"weight_versions":null`, "Blue."},
		{"populated", `,"weight_versions":[{"version":"v1","start":0,"end":3}]`, "Blue."},
		{"unknown control", `,"example_unknown_probe":true`, "Blue."},
		{"malformed without extension", "", ""},
		{"malformed choice", `,"weight_versions":null`, ""},
	} {
		m := fmt.Sprintf(`{"role":"assistant","content":%q}`, c.message)
		if c.message == "" {
			m = "42"
		}
		body := fmt.Sprintf(`{"id":"chatcmpl-lab","object":"chat.completion","created":123,"model":"lab-engine","choices":[{"index":0,"message":%s,"finish_reason":"stop"%s}],"usage":{"prompt_tokens":36,"completion_tokens":3,"total_tokens":39}}`, m, c.extra)
		if !json.Valid([]byte(body)) {
			panic("Invalid test fixture")
		}
		res, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, []byte(body), nil)
		row := map[string]any{"case": c.name, "ok": err == nil, "input": json.RawMessage(body)}
		if err != nil {
			row["error"] = err.Error()
		} else {
			row["result"] = json.RawMessage(res.Body)
		}
		rows = append(rows, row)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(map[string]any{"commit": os.Args[1], "go": runtime.Version(), "scope": "In-process default Chat to Chat translation", "cases": rows}); err != nil {
		panic(err)
	}
}
