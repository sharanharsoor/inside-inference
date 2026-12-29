"$SR_PY" - <<'PY'
import socket
for port in (18001, 18002, 18899, 18080, 19190, 60051):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"STOP: port {port} unavailable: {error}")
        print(port, "available at this instant")
PY
