docker info --format 'CPUs {{.NCPU}}  Memory bytes {{.MemTotal}}'
docker ps -a --filter name=guide-capstone-engine --filter name=guide-second-engine
lsof -nP -iTCP:18010 -iTCP:18011 -sTCP:LISTEN
