// Invoke the published llm-d-router queue and prefix scorers with explicit fixtures.
// The caller supplies the prefix match. No producer, weighted picker or network runs here.
package main

import (
	"context"
	"encoding/json"
	"os"
	"time"

	dl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attr "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
)

type observation struct {
	Replica string
	Waiting *int
	Matched *int
}

type result struct {
	observation
	QueueScore  *float64
	PrefixScore float64
}

func main() {
	var inputs [][]observation
	if err := json.NewDecoder(os.Stdin).Decode(&inputs); err != nil {
		panic(err)
	}
	ctx := context.Background()
	queue := queuedepth.NewQueueScorer()
	producer := "lab"
	affinity, err := prefix.New(ctx, prefix.PrefixCacheScorerPluginType, producer)
	if err != nil {
		panic(err)
	}
	key := attr.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(producer)
	var output [][]result
	for _, example := range inputs {
		var endpoints []sched.Endpoint
		for _, row := range example {
			m := &dl.Metrics{}
			if row.Waiting != nil {
				m.WaitingQueueSize = *row.Waiting
				m.UpdateTime = time.Now()
			}
			ep := sched.NewEndpoint(&dl.EndpointMetadata{}, m, nil)
			if row.Matched != nil {
				ep.Put(key, attr.NewPrefixCacheMatchInfo(*row.Matched, 2, 8))
			}
			endpoints = append(endpoints, ep)
		}
		qScores := queue.Score(ctx, nil, endpoints)
		pScores := affinity.Score(ctx, nil, endpoints)
		var rows []result
		for i, ep := range endpoints {
			r := result{observation: example[i], PrefixScore: pScores[ep]}
			if score, ok := qScores[ep]; ok {
				r.QueueScore = &score
			}
			rows = append(rows, r)
		}
		output = append(output, rows)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(output); err != nil {
		panic(err)
	}
}
