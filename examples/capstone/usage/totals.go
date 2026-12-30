package main

import (
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func main() {
	engine := protocolcodec.NewBuiltinEngine()
	for _, tc := range []struct {
		name  string
		usage string
	}{
		{"consistent", `{"prompt_tokens":14,"completion_tokens":11,"total_tokens":25}`},
		{"inconsistent_over", `{"prompt_tokens":14,"completion_tokens":11,"total_tokens":182}`},
		{"undercount", `{"prompt_tokens":14,"completion_tokens":11,"total_tokens":24}`},
		{"usage_absent", ``},
		{"total_missing", `{"prompt_tokens":14,"completion_tokens":11}`},
		{"reasoning_in_completion", `{"prompt_tokens":14,"completion_tokens":168,"total_tokens":182,"completion_tokens_details":{"reasoning_tokens":157}}`},
	} {
		body := `{"id":"fixture","object":"chat.completion","model":"fixture-model","choices":[{"index":0,"message":{"role":"assistant","content":"The derivative is 2x."},"finish_reason":"stop"}]`
		if tc.usage != "" {
			body += `,"usage":` + tc.usage
		}
		body += `}`
		raw, _, _, rawErr := (protocolcodec.OpenAIChatCodec{}).DecodeResponse([]byte(body), llmprotocol.DefaultPolicy())
		_, _, _, engineErr := engine.DecodeResponse(llmprotocol.OpenAIChatV1, []byte(body))
		_, translateErr := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, []byte(body), nil)
		fmt.Printf("%s raw_codec=%v direct_validation=%v engine=%v translate=%v\n", tc.name, rawErr, llmprotocol.ValidateUsage(raw.Usage), engineErr, translateErr)
		if tc.name == "inconsistent_over" {
			raw.Usage.OutputReasoning = llmprotocol.TokenCount{Value: llmprotocol.Int64(157), Provenance: llmprotocol.UsageEstimated}
			fmt.Printf("reasoning_only_validation=%v\n", llmprotocol.ValidateUsage(raw.Usage))
			raw.Usage.OutputTotal = llmprotocol.TokenCount{Value: llmprotocol.Int64(168), Provenance: llmprotocol.UsageDerived}
			raw.Usage.OutputOther = llmprotocol.TokenCount{Value: llmprotocol.Int64(11), Provenance: llmprotocol.UsageAuthoritative}
			fmt.Printf("reconciled_validation=%v\n", llmprotocol.ValidateUsage(raw.Usage))
		}
		chunk := `{"id":"fixture","object":"chat.completion.chunk","model":"fixture-model","choices":[{"index":0,"delta":{"role":"assistant","content":"The derivative is 2x."},"finish_reason":null}]}`
		finish := `{"id":"fixture","object":"chat.completion.chunk","model":"fixture-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`
		chunks := []string{chunk, finish}
		if tc.usage != "" {
			chunks = append(chunks, `{"id":"fixture","object":"chat.completion.chunk","model":"fixture-model","choices":[],"usage":`+tc.usage+`}`)
		}
		sse := "data: " + strings.Join(chunks, "\n\ndata: ") + "\n\ndata: [DONE]\n\n"
		_, _, streamErr := engine.DecodeResponseStream(llmprotocol.OpenAIChatV1, []byte(sse), llmprotocol.StreamContext{})
		fmt.Printf("%s stream=%v\n", tc.name, streamErr)
	}
}
