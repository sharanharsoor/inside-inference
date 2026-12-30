package main

import (
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

type ModelResponse struct{ Usage TokenUsage }

func main() {
	prefix := "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n"
	finish := "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	single := "data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":8,\"total_tokens\":20}}\n\n"
	multi := "data: {\"usage\":{\"prompt_tokens\":12,\n" + "data: \"completion_tokens\":8,\"total_tokens\":20}}\n\n"
	// The same final object can occupy one data field or two.
	earlier := "data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"total_tokens\":15}}\n\n"
	zero := "data: {\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0,\"total_tokens\":0}}\n\n"
	for _, tc := range []struct{ name, usage string }{
		{"single-line", single},
		{"multiline", multi},
		{"CR-only", single},
		{"stale-before-multiline", earlier + multi},
		{"no-usage", ""},
		{"reported-zero", zero},
	} {
		body := []byte(prefix + finish + tc.usage + "data: [DONE]\n\n")
		if tc.name == "CR-only" {
			body = []byte(strings.ReplaceAll(string(body), "\n", "\r"))
		}
		decoder := (protocolcodec.OpenAIChatCodec{}).NewDecoder(llmprotocol.StreamContext{Source: llmprotocol.OpenAIChatV1, Target: llmprotocol.OpenAIChatV1, PublicModel: "model"}, llmprotocol.DefaultPolicy())
		events, _, err := decoder.Push(body)
		final, _, finalErr := decoder.Finalize(nil)
		events = append(events, final...)
		completed := false
		var decodedUsage llmprotocol.Usage
		for _, event := range events {
			if event.Type == llmprotocol.EventResponseCompleted {
				completed = true
			}
			if event.Usage != nil {
				decodedUsage = *event.Usage
			}
		}
		parsed := parseStreamingUsage(body)
		neutralTotal := int64(-1)
		if decodedUsage.Total.Value != nil {
			neutralTotal = *decodedUsage.Total.Value
		}
		fmt.Printf("%s: decode_error=%v finalize_error=%v completed=%v parser_usage=%+v complete=%v neutral_total=%+v\n", tc.name, err, finalErr, completed, parsed, parsed.Complete(), neutralTotal)
	}
}
