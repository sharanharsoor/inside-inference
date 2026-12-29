// A transport adapter for the unmodified llm-d-inference-sim v0.8.2 packages.
// Each process has one simulator. HTTP stays in memory. The control pipe uses JSON lines.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	sim "github.com/llm-d/llm-d-inference-sim/pkg/llm-d-inference-sim"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	"github.com/valyala/fasthttp/fasthttputil"
)

type call struct{ Method, Path, ID, Body, Action string }
type reply struct {
	Status        int
	Pod, ID, Body string
}

func require(err error) {
	if err != nil {
		panic(err)
	}
}

func send(client *http.Client, q call) reply {
	req, err := http.NewRequest(q.Method, "http://sim.local"+q.Path, strings.NewReader(q.Body))
	require(err)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-ID", q.ID)
	resp, err := client.Do(req)
	require(err)
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	require(err)
	return reply{resp.StatusCode, resp.Header.Get("X-Inference-Pod"), resp.Header.Get("X-Request-Id"), string(body)}
}

func main() {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	config, err := common.ParseCommandParamsAndLoadConfig()
	require(err)
	// The CLI normally probes an external hub. Select the built-in simple tokenizer directly.
	config.ZMQEndpoint = ""
	logger := logr.Discard()
	engine, err := sim.New(logger)
	require(err)
	engine.Context.Config = config
	engine.Context.Tokenizer = tokenizer.NewSimpleTokenizer()
	require(engine.InitializeSim(ctx))
	ln := fasthttputil.NewInmemoryListener()
	done := make(chan error, 1)
	go func() { done <- communication.New(logger, engine).StartHTTPServer(ctx, ln) }()
	client := &http.Client{
		Timeout: 5 * time.Second,
		Transport: &http.Transport{
			DialContext: func(_ context.Context, _, _ string) (net.Conn, error) { return ln.Dial() },
		},
	}
	enc := json.NewEncoder(os.Stdout)
	scanner := bufio.NewScanner(os.Stdin)
	pending := map[string]chan reply{}
	for scanner.Scan() {
		var q call
		require(json.Unmarshal(scanner.Bytes(), &q))
		switch q.Action {
		case "background":
			c := make(chan reply, 1)
			pending[q.ID] = c
			go func(q call) { c <- send(client, q) }(q)
			require(enc.Encode(map[string]string{"started": q.ID}))
		case "finish":
			require(enc.Encode(<-pending[q.ID]))
			delete(pending, q.ID)
		default:
			require(enc.Encode(send(client, q)))
		}
	}
	require(scanner.Err())
	if len(pending) != 0 {
		fmt.Fprintln(os.Stderr, "uncollected background requests")
	}
	client.CloseIdleConnections()
	cancel()
	require(<-done)
}
