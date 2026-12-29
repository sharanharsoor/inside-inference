// Demonstration external metric for a disposable Kind cluster only.
// One synthetic metric, no client credentials, no per-tenant access policy.
// The in-memory key expires with this process. Only its public certificate is served.
package main

import (
	"bufio"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"log"
	"math/big"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const (
	api       = "external.metrics.k8s.io/v1beta1"
	metric    = "sim_outstanding"
	namespace = "inference-bridge"
	serverDNS = "queue-adapter." + namespace + ".svc"
	sourceDNS = "queue-source." + namespace + ".svc.cluster.local."
)

type object = map[string]any
type queue struct{ Waiting, Running int }

func readOne(ctx context.Context, address string) (queue, error) {
	var q queue
	req, err := http.NewRequestWithContext(ctx, "GET", "http://"+net.JoinHostPort(address, "8000")+"/metrics", nil)
	if err != nil {
		return q, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return q, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return q, errors.New("metrics backend unavailable")
	}
	lines := bufio.NewScanner(resp.Body)
	seen := map[string]bool{}
	for lines.Scan() {
		line := lines.Text()
		if !strings.HasPrefix(line, "vllm:num_requests_") {
			continue
		}
		key := strings.SplitN(line, "{", 2)[0]
		if key != "vllm:num_requests_running" && key != "vllm:num_requests_waiting" {
			continue
		}
		if seen[key] {
			return q, errors.New("duplicate metric")
		}
		seen[key] = true
		fields := strings.Fields(line)
		value, err := strconv.Atoi(fields[len(fields)-1])
		if err != nil || value < 0 {
			return q, errors.New("invalid metric")
		}
		if key == "vllm:num_requests_running" {
			q.Running = value
		} else {
			q.Waiting = value
		}
	}
	if len(seen) != 2 || lines.Err() != nil {
		return q, errors.New("missing metric")
	}
	return q, nil
}

func sample(ctx context.Context) ([]queue, error) {
	ctx, cancel := context.WithTimeout(ctx, 2500*time.Millisecond)
	defer cancel()
	addresses, err := net.DefaultResolver.LookupHost(ctx, sourceDNS)
	if err != nil || len(addresses) == 0 {
		return nil, errors.New("no metric endpoints")
	}
	observations := []queue{}
	for _, addr := range addresses {
		q, err := readOne(ctx, addr)
		if err != nil {
			return nil, err
		}
		observations = append(observations, q)
	}
	return observations, nil
}

func handle(w http.ResponseWriter, r *http.Request) {
	base := "/apis/" + api
	w.Header().Set("Content-Type", "application/json")
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	switch strings.TrimSuffix(r.URL.Path, "/") {
	case base:
		json.NewEncoder(w).Encode(object{"kind": "APIResourceList", "apiVersion": "v1",
			"groupVersion": api, "resources": []object{{"name": metric, "singularName": "", "namespaced": true,
				"kind": "ExternalMetricValueList", "verbs": []string{"get", "list"}}}})
	case base + "/namespaces/" + namespace + "/" + metric:
		readings, err := sample(r.Context())
		stamp := time.Now().UTC().Format(time.RFC3339Nano)
		if err != nil {
			log.Printf("metric unavailable %s", stamp)
			w.WriteHeader(http.StatusServiceUnavailable)
			json.NewEncoder(w).Encode(object{"apiVersion": "v1", "kind": "Status", "status": "Failure",
				"message": "simulator telemetry unavailable", "reason": "ServiceUnavailable", "code": 503})
			return
		}
		sum := 0
		for _, q := range readings {
			sum += q.Running + q.Waiting
		}
		log.Printf("sample %s total=%d replicas=%v", stamp, sum, readings)
		json.NewEncoder(w).Encode(object{"kind": "ExternalMetricValueList", "apiVersion": api,
			"metadata": object{}, "items": []object{{"metricName": metric, "metricLabels": object{},
				"timestamp": stamp, "value": strconv.Itoa(sum)}}})
	default:
		w.WriteHeader(http.StatusNotFound)
	}
}

func main() {
	pub, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		log.Fatal(err)
	}
	cert := x509.Certificate{SerialNumber: big.NewInt(1),
		DNSNames: []string{serverDNS}, NotBefore: time.Now().Add(-time.Minute),
		NotAfter: time.Now().Add(time.Hour), KeyUsage: x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign,
		IsCA: true, BasicConstraintsValid: true, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}
	der, err := x509.CreateCertificate(rand.Reader, &cert, &cert, pub, key)
	if err != nil {
		log.Fatal(err)
	}
	public := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	srv := &http.Server{Addr: ":9443", Handler: http.HandlerFunc(handle), ReadHeaderTimeout: 4 * time.Second,
		TLSConfig: &tls.Config{MinVersion: tls.VersionTLS12,
			Certificates: []tls.Certificate{{Certificate: [][]byte{der}, PrivateKey: key}}}}
	go func() {
		mux := http.NewServeMux()
		mux.HandleFunc("GET /cert", func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, string(public)) })
		info := &http.Server{Addr: ":9091", Handler: mux, ReadHeaderTimeout: 4 * time.Second}
		log.Fatal(info.ListenAndServe())
	}()
	log.Fatal(srv.ListenAndServeTLS("", ""))
}
