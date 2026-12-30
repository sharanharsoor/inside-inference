"""Read saved lab results offline. No services or accounts are needed."""

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "lab" / "inference-results"


def read(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise SystemExit(f"Evidence check failed. {message}")


def host_port(snapshot, service, port):
    published = snapshot["containers"][service]["published"]
    (binding,) = published[f"{port}/tcp"]
    check(binding["HostIp"] == "127.0.0.1", "Expected a loopback binding.")
    return binding["HostPort"]


def ports():
    """Match Mac ports to container listeners."""
    base = read("phase01/base.json")
    print("Saved Docker bindings | phase01/base.json")
    print("Mac port    Container port    Purpose")
    for service, port, purpose in [
        ("envoy-container", 8899, "Envoy receives chat"),
        ("router-container", 8080, "Router management"),
        ("router-container", 50051, "Envoy consults the router"),
        ("router-container", 9190, "Router metrics"),
        ("redis", 6379, "Redis stores saved turns"),
    ]:
        host = host_port(base, service, port)
        print(f"{host:<12}{port:<18}{purpose}")
    management = host_port(base, "router-container", 8080)
    probe = base["health"][management]
    result = f"HTTP {probe['status']} ({probe['observed']['status']})"
    print(f"\nGET /health on {management} returned {result}.")
    print("Inside Docker, Envoy uses 50051 and the router uses Redis on 6379.")
    print("This health check sent no chat. Look for a delivery at the handler.")


def chat():
    """Read the hosted replies and reported token counts."""
    saved = read("phase01/hosted-summary.json")
    probe = saved["chat"]
    turns = saved["turns"]
    first, linked = turns["usage"]
    print("Hosted run | phase01/hosted-summary.json")
    print(f"Chat reported model {probe['model']}. Counts are in tokens.")
    print("Operation        Input  Output  Reply")
    for name, counts, answer in [
        ("Chat", probe["usage"], probe["answer"]),
        ("Save order", first, turns["saved_output"]),
        ("Linked question", linked, turns["linked_output"]),
    ]:
        inputs = counts.get("input_tokens", counts.get("prompt_tokens"))
        outputs = counts.get("output_tokens", counts.get("completion_tokens"))
        check(inputs + outputs == counts["total_tokens"], "Token counts disagree.")
        print(f"{name:<16}{inputs:>6}{outputs:>8}  {answer}")
    check(
        turns["same_id"] and turns["stored_input_contains_marker"],
        "The saved record did not match the first turn.",
    )
    print("\nThe saved ID matched. The stored input contained the order number.")
    print("To see what reached a separate test backend, try the memory command.")


def transcript(row):
    """Read one handler call, ignoring item IDs."""
    (messages,) = row["messages_seen"]
    return [(m["role"], m["content"]) for m in messages]


def memory():
    """See which messages reached the test handler."""
    rows = read("phase01/retention.json")["rows"]
    save, get, alone, linked, missing, manual, again = rows
    for lookup in (get, again):
        check(
            lookup["request"] == lookup["id"] == save["id"],
            "The two reads must return the original saved ID.",
        )
    expected = dict(alone["request"], previous_response_id=save["id"])
    check(
        "previous_response_id" not in alone["request"]
        and linked["request"] == expected,
        "The two questions should differ only by the previous ID.",
    )
    check(
        missing["request"] == linked["id"] and missing["code"] == 404,
        "Expected a failed lookup of the linked turn.",
    )
    check(
        save["request"]["store"]
        and not linked["request"]["store"]
        and save["ttl"] > 0
        and linked["ttl"] == -2,
        "The save options and Redis lifetimes disagree.",
    )
    check(transcript(linked) == transcript(manual), "Manual replay differs.")

    print("Local test handler | phase01/retention.json")
    labels = {
        "save": "Save the first turn",
        "read": "Read the first ID",
        "no-context": "Ask alone",
        "linked": "Ask with first ID",
        "try-read-transient": "Read the unsaved ID",
        "manual": "Send all messages",
        "read-original-again": "Read first ID again",
    }
    print("   Operation             HTTP   Backend calls   Reply")
    for number, row in enumerate(rows, 1):
        calls = row["backend_calls"]
        check(calls == len(row["messages_seen"]), "Call count differs from log.")
        print(
            f"{number}. {labels[row['label']]:<22}{row['code']} {calls:>10}"
            f"         {row['answer'] or '(no answer)'}"
        )
    total = sum(r["backend_calls"] for r in rows)
    print(f"\n{len(rows)} client requests, {total} backend calls.")
    print("Requests 3 and 4 used store=false. Request 4 added the first ID.")
    for number, row in [(3, alone), (4, linked)]:
        print(f"\nMessages at the handler for request {number}")
        for role, content in transcript(row):
            print(f"  {role:<11}{content}")
    print(f"\nRedis time to live after request 1 was {save['ttl']:,} seconds.")
    print(f"Request 4 returned a new ID. Its key was absent (TTL {linked['ttl']}).")


def restart():
    """Compare health checks across two restarts."""
    print("Management checks | phase01 snapshots and post-restart.json")
    print("Checkpoint    8380      8381      Router via CLI      Chat port")
    for label, filename in [
        ("Baseline", "base"),
        ("Plan", "planned"),
        ("Activation", "changed"),
        ("Restore", "restored"),
    ]:
        snapshot = read(f"phase01/{filename}.json")
        probes = []
        for port in ("8380", "8381"):
            probe = snapshot["health"][port]
            if probe.get("error") == "ConnectionRefusedError":
                probes.append("refused")
            else:
                probes.append(str(probe["status"]))
        (status,) = (s for s in snapshot["status"] if s.startswith("Router "))
        report = status.split(maxsplit=1)[1]
        chat_port = host_port(snapshot, "envoy-container", 8899)
        print(f"{label:<14}{probes[0]:<10}{probes[1]:<10}{report:<20}{chat_port}")

    original = read("phase01/retention.json")["rows"][0]
    after = read("phase01/post-restart.json")
    check(
        after["original"] == after["id"] == original["id"]
        and after["status"] == 200
        and after["answer"] == original["answer"],
        "The original response did not match after both restarts.",
    )
    print(f"\nOriginal ID after both restarts | HTTP 200 | {after['answer']}")
    print("These are separate checks. They cannot show continuous uptime.")


def staging():
    """Compare what two CLI builds saved with the ports that answered."""
    evidence = read("phase01/live-staging.json")
    rows = evidence["rows"]
    stages = ["initial", "parent", "fixed", "fixed", "activated"]
    check([row["stage"] for row in rows] == stages, "Unexpected order of events.")
    check(len({row["image"] for row in rows}) == 1, "The router image changed.")
    check(rows[1]["remote_guidance"] and rows[2]["pending_guidance"],
          "Check how each CLI handled the local stack.")
    check(rows[3]["unchanged"], "Expected the same candidate on the second apply.")
    print("CLI builds | " + "  ".join(
        f"{name} {rev[:8]}" for name, rev in evidence["versions"].items()
    ))
    print("Step           Exit   Saved   Pending   HTTP 200 on Mac")
    names = ("Start", "Parent apply", "Fixed apply", "Apply again", "Serve")
    for name, row in zip(names, rows):
        (host,) = [port for port, status in row["health"].items() if status == 200]
        check(row["health"].get("8470" if host == "8471" else "8471")
              == "ConnectionRefusedError", "The other port also answered.")
        (binding,) = row["ports"][f"{int(host) - 390}/tcp"]
        check(binding["HostPort"] == host and binding["HostIp"] == "127.0.0.1",
              "Health and the recorded publication disagree.")
        pending = "yes" if row["pending"] else "no"
        print(f"{name:<15}{row.get('exit_code', '-')!s:<7}{row['stored_port']:<8}"
              f"{pending:<10}{host}")


def outage():
    """Compare management and chat during an outage."""
    (event,) = read("phase09/down.json")
    health = event["management"]
    check(
        event["direct"]["error"] == "ConnectionRefusedError",
        "Expected the direct backend connection to be refused.",
    )
    print("Later outage experiment | phase09/down.json")
    print(f"Management       HTTP {health['status']}  {health['health']}")
    print("Direct backend   Connection refused")
    print(f"Chat via Envoy   HTTP {event['routed']['status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for command in (ports, chat, memory, restart, staging, outage):
        subparser = commands.add_parser(command.__name__, help=command.__doc__)
        subparser.set_defaults(run=command)
    parser.parse_args().run()
