docker context show
docker info --format '{{.OSType}} {{.Architecture}} {{.NCPU}} CPUs {{.MemTotal}} bytes'
docker ps -a --format '{{.Names}}' | grep -E '^(pool9-|deep-lab-|guide-capstone-engine|sr-capstone-)' || true
for port in 8280 8281 8380 8381 9099 9199 9390 9490 50251 50351 6579 6679 18010; do
  lsof -nP -iTCP:"$port" -sTCP:LISTEN || true
done
