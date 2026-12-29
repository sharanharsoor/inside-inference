python3 -B tools/route_lab.py stop
docker ps -a --filter name=book-route --format '{{.Names}}'
