// Compare three Go codec policies in the pinned later router checkout.
// This runs inside one process and never starts a proxy or an inference server.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func main() {
	if len(os.Args) != 2 {
		panic("Supply the checkout revision")
	}
	reply := `{"id":"chatcmpl-lab","object":"chat.completion","created":123,"model":"lab-engine","choices":[{"index":0,"message":%s,"finish_reason":"stop"%s}],"usage":{"prompt_tokens":36,"completion_tokens":3,"total_tokens":39}}`
	plain := `{"role":"assistant","content":"Blue."}`
	extra := `{"role":"assistant","content":"Blue.","extra_content":{"lab":true}}`
	version := `,"weight_versions":[{"version":"v1","start":0,"end":3}]`
	unknown := `,"example_unknown_probe":true`
	rows := []map[string]any{}
	for _, fixture := range []struct{ name, message, suffix string }{
		{"plain", plain, ""},
		{"null", plain, `,"weight_versions":null`},
		{"versions", plain, version},
		{"unknown", plain, unknown},
		{"both", plain, version + unknown},
		{"nested", extra, ""},
		{"malformed", "42", ""},
	} {
		body := []byte(fmt.Sprintf(reply, fixture.message, fixture.suffix))
		if !json.Valid(body) {
			panic("Invalid test fixture")
		}
		row := map[string]any{"case": fixture.name, "input": json.RawMessage(body)}
		for _, name := range []string{"default", "no_source", "strict"} {
			policy := llmprotocol.DefaultPolicy()
			if name == "no_source" {
				policy.SourcePreservation = llmprotocol.SourceDisabled
			}
			if name == "strict" {
				policy.RejectUnknownUpstreamFields = true
			}
			engine, err := protocolcodec.NewEngine(protocolcodec.NewBuiltinRegistry(), policy)
			if err != nil {
				panic(err)
			}
			chat := llmprotocol.OpenAIChatV1
			result, err := engine.TranslateResponse(chat, chat, body, nil)
			out := map[string]any{"ok": err == nil, "diagnostics": result.Diagnostics}
			if err != nil {
				out["error"] = err.Error()
			} else {
				out["body"] = json.RawMessage(result.Body)
			}
			row[name] = out
		}
		rows = append(rows, row)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(map[string]any{
		"go":     runtime.Version(),
		"commit": os.Args[1],
		"cases":  rows,
		"scope":  "Synthetic buffered Chat to Chat translation in process, no mutations",
	}); err != nil {
		panic(err)
	}
}
