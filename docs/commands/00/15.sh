docker ps -a --filter name=sr-learning --format '{{.Names}} {{.Status}}'
docker volume ls --filter name=sr-learning --format '{{.Name}}'
docker network ls --filter name=sr-learning --format '{{.Name}}'
for port in 8080 8899 9190 50051 6379; do
  lsof -nP -iTCP:"$port" -sTCP:LISTEN
done
