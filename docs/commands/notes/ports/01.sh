(
  set -eu
  cid=$(docker run -d --rm -w /tmp -p 127.0.0.1:18180:8000 \
    python:3.12-alpine python -m http.server 8001 --bind 0.0.0.0)
  trap 'docker stop -t 2 "$cid" >/dev/null' EXIT

  wait_for_http() {
    docker exec "$cid" python -c '
import http.client, sys, time
for _ in range(30):
    try:
        c = http.client.HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=1)
        c.request("GET", "/")
        if c.getresponse().status == 200:
            print("HTTP 200 inside on", sys.argv[1])
            break
    except OSError:
        pass
    finally:
        c.close()
    time.sleep(0.1)
else:
    raise SystemExit("No HTTP 200 inside the container")
' "$1"
  }

  host_probe() {
    curl --noproxy '*' --max-time 3 -fsS -o /dev/null \
      -w 'Host HTTP status %{http_code}\n' http://127.0.0.1:18180/
  }

  wait_for_http 8001
  docker port "$cid"
  host_probe || echo "The first host request failed as predicted"
  docker exec -d "$cid" python -m http.server 8000 --bind 0.0.0.0
  wait_for_http 8000
  docker port "$cid"
  host_probe
)
