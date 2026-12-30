"""Sources for Chapters 0 to 2, keyed by chapter and one-based fence number."""

BOOK = "lab/inference-learning-workbook/"
MACHINE = BOOK + "phase-00-machine-and-request.md#"
ROUTER = BOOK + "phase-01-operate-semantic-router.md#"
POLICY = BOOK + "phase-02-semantic-router-internals.md#"
ORDER = BOOK + "assets/phase-01/"
ROUTE = BOOK + "assets/phase-02/"
ENGINES = BOOK + "assets/phase-09/"
INVENTORY = "lab/inference-results/phase00/"
ORDERS = "lab/inference-results/phase01/"
ROUTES = "lab/inference-results/phase02/"
EXAMPLES = "examples/routing/"

CHECKOUT = "chapters/00.md#a-place-to-run-the-examples"
INSTALL = "chapters/00.md#optional-live-setup-part-one"
START = "chapters/00.md#optional-live-setup-part-two"
CHAT = "chapters/00.md#send-a-chat-through-the-customers-entrance"
GATEWAY = "examples/first-gateway.yaml"
PROBE = ORDER + "gemini_lab.py"
HOST = INVENTORY + "host.json"
PORTS = INVENTORY + "port-ledger.md"
HOSTED = ORDERS + "hosted-summary.json"
FIRST = "tools/first_requests.py"
OUTAGE = "lab/inference-results/phase09/down.json"

TURN_A = "chapters/01.md#turn-a-the-customer-gives-us-a-fact"
RETAIN = ROUTER + "create-the-first-retained-turn"
REDIS = ORDER + "redis_lab.py"
REPEAT = "chapters/01.md#optional-live-repeat-without-a-model-account"
MANUAL = ORDER + "receipts.md#repeat-without-any-hosted-account"
REPLAY = "tools/replay_orders.sh"
HANDLER = ORDER + "retention_control.py"
MEMORY = ORDERS + "retention.json"
BASE = ORDER + "retention-8080.yaml"
MOVE = ORDER + "retention-8081.yaml"

DOORS = "chapters/02.md#open-the-two-doors"
TUTORS = "chapters/02.md#optional-exam-with-two-real-engines"
LAUNCH = "tools/route_lab.py"
QUESTIONS = "tools/route_questions.py"
INSPECT = "tools/inspect_routing.py"
LEDGER = ROUTE + "invoice_control.py"
UPDATE = "tools/invoice_update.py"
EXAM = "tools/tutor_check.py"
QWEN = ENGINES + "serve.sh"
SMOL = ROUTE + "second_engine.sh"
D3 = ROUTE + "decision-model/"

MAP = {
    0: {
        # The opening curl assumes an existing stack. The direct probe predates
        # the routed chat in hosted-summary.json and has its own lab notes.
        1: ("Live command", INSTALL, START, GATEWAY),
        2: (
            "Recorded output",
            START,
            PORTS,
            ROUTER + "why-health-answered-on-a-different-door",
        ),
        3: (
            "Example input",
            PROBE,
            ROUTER + "12-prove-the-support-app-can-reach-a-model",
        ),
        4: (
            "Recorded output",
            PROBE,
            ROUTER + "12-prove-the-support-app-can-reach-a-model",
        ),
        5: ("Setup", "lab/README.md#what-is-here", FIRST),
        6: ("Offline check", HOST),
        7: ("Offline output", HOST),
        8: (
            "Live command",
            MACHINE + "the-mac-and-linux-container-environment-are-different-layers",
            HOST,
        ),
        9: ("Setup", CHECKOUT, PROBE),
        10: ("Recorded output", HOST),
        11: (
            "Setup",
            GATEWAY,
            ROUTER + "write-down-the-intended-contract-before-activating-it",
        ),
        12: ("Recorded output", GATEWAY),
        13: (
            "Live command",
            GATEWAY,
            ROUTER + "write-down-the-intended-contract-before-activating-it",
        ),
        14: ("Setup", INSTALL, PROBE),
        15: ("Setup", INSTALL, PORTS),
        16: ("Live lab", INSTALL, PROBE, GATEWAY),
        17: ("Live command", START, HOST, PORTS),
        18: ("Recorded output", START, PORTS),
        19: ("Recorded output", PORTS, HOST),
        20: ("Live command", START, GATEWAY),
        21: ("Recorded output", GATEWAY, ROUTER + "14-send-one-real-chat-and-trace-it"),
        22: ("Live command", START, PORTS),
        23: ("Recorded output", MACHINE + "where-do-the-container-names-work", PORTS),
        24: ("Live command", INSTALL, START, GATEWAY),
        25: ("Live command", START, GATEWAY, PROBE),
        26: ("Recorded output", GATEWAY, ROUTER + "14-send-one-real-chat-and-trace-it"),
        27: ("Offline check", HOSTED, CHECKOUT),
        28: ("Offline output", HOSTED),
        29: ("Live command", START, CHAT, GATEWAY),
        30: ("Recorded output", ROUTER + "14-send-one-real-chat-and-trace-it", GATEWAY),
        31: ("Offline check", FIRST, OUTAGE, ENGINES + "capstone.py"),
        32: ("Offline output", FIRST, OUTAGE),
        33: ("Cleanup", START, ROUTER + "110-stop-and-resume-deliberately"),
    },
    1: {
        # Hosted conversation, including a read of just the first key.
        1: ("Live command", INSTALL, START, GATEWAY),
        2: ("Live command", TURN_A, RETAIN),
        3: ("Recorded output", HOSTED, RETAIN),
        4: (
            "Live command",
            START,
            ROUTER + "inspect-todays-storage-configuration",
            GATEWAY,
        ),
        5: (
            "Recorded output",
            ROUTER + "inspect-todays-storage-configuration",
            GATEWAY,
        ),
        6: (
            "Live command",
            TURN_A,
            REDIS,
            ROUTER + "establish-access-to-the-actual-response-store",
        ),
        7: ("Recorded output", REDIS, RETAIN),
        8: ("Live command", REDIS, RETAIN),
        9: ("Recorded output", REDIS, RETAIN, HOSTED),
        10: (
            "Live command",
            TURN_A,
            ROUTER + "retrieve-the-saved-answer-without-generating-again",
        ),
        11: (
            "Recorded output",
            ROUTER + "retrieve-the-saved-answer-without-generating-again",
            HOSTED,
        ),
        12: ("Live command", TURN_A, ROUTER + "continue-with-a-different-question"),
        13: ("Recorded output", HOSTED, ROUTER + "continue-with-a-different-question"),
        14: ("Offline check", FIRST, HOSTED, CHECKOUT),
        15: ("Offline output", FIRST, HOSTED),
        16: ("Cleanup", START, ROUTER + "110-stop-and-resume-deliberately"),
        # The isolated replay has a different stack name, port offset and handler.
        17: ("Code excerpt", HANDLER, BASE),
        18: ("Offline check", FIRST, ORDERS + "base.json", REPLAY),
        19: ("Offline output", FIRST, ORDERS + "base.json"),
        20: ("Setup", CHECKOUT, REPLAY),
        21: ("Setup", REPLAY, MANUAL),
        22: ("Live lab", REPLAY, BASE, HANDLER),
        23: ("Offline check", FIRST, MEMORY, HANDLER),
        24: ("Offline output", FIRST, MEMORY),
        25: ("Offline output", HANDLER, MEMORY, FIRST),
        26: ("Offline output", FIRST, MEMORY),
        27: ("Live command", REPLAY, BASE, MOVE),
        28: ("Recorded output", REPLAY, ORDERS + "merge-plan.json"),
        29: ("Live command", REPEAT, REPLAY, MOVE),
        30: ("Live lab", REPLAY, MOVE, ORDER + "stack_probe.py"),
        31: ("Recorded output", REPLAY, ORDERS + "changed.json"),
        32: ("Cleanup", REPLAY, BASE, ORDERS + "post-restart.json"),
        33: (
            "Offline check",
            FIRST,
            ORDERS + "changed.json",
            ORDERS + "post-restart.json",
        ),
        34: (
            "Offline output",
            FIRST,
            ORDERS + "restored.json",
            ORDERS + "post-restart.json",
        ),
        35: ("Offline check", FIRST, ORDERS + "live-staging.json", ORDER + "staging.md"),
        36: ("Offline output", FIRST, ORDERS + "live-staging.json", ORDERS + "regression.json"),
        37: ("Example input", LEDGER, ROUTES + "billsemantic17.json"),
    },
    2: {
        # The invoice clerk and the two stamped replies are separate fixtures.
        1: ("Example input", LEDGER, ROUTES + "billsemantic17.json"),
        2: ("Code excerpt", LEDGER, ROUTES + "billsemantic17.json"),
        3: ("Recorded output", ROUTES + "billsemantic17.json", LEDGER),
        4: ("Example input", QUESTIONS, EXAMPLES + "keywords.json"),
        5: ("Configuration", ROUTES + "off.yaml", QUESTIONS),
        6: ("Configuration", ROUTES + "off.yaml", ROUTE + "fixture_backends.py"),
        7: ("Offline check", QUESTIONS, EXAMPLES + "keywords.json", CHECKOUT),
        8: (
            "Offline output",
            QUESTIONS,
            EXAMPLES + "keywords.json",
            ROUTES + "off.yaml",
        ),
        9: (
            "Offline check",
            INSPECT,
            ROUTES + "billoff17.json",
            ROUTES + "billexact17.json",
        ),
        10: (
            "Offline output",
            INSPECT,
            ROUTES + "billsemantic17.json",
            ROUTES + "billsemantic18.json",
        ),
        11: ("Recorded output", ROUTES + "billsemantic17.json", LEDGER),
        12: (
            "Offline check",
            INSPECT,
            ROUTES + "semantic-full.json",
            ROUTES + "relaxed-full.json",
        ),
        13: (
            "Offline output",
            INSPECT,
            ROUTES + "semantic-events.jsonl",
            ROUTES + "relaxed-events.jsonl",
        ),
        14: (
            "Offline check",
            UPDATE,
            EXAMPLES + "update-off.json",
            EXAMPLES + "update-exact.json",
        ),
        15: (
            "Offline output",
            UPDATE,
            EXAMPLES + "update-semantic.json",
            EXAMPLES + "update-strict.json",
        ),
        16: (
            "Configuration",
            EXAMPLES + "selective.yaml",
            UPDATE,
            EXAMPLES + "update-selective.json",
        ),
        17: (
            "Offline check",
            QUESTIONS,
            EXAMPLES + "subject.json",
            ROUTE + "config.domain.yaml",
        ),
        18: ("Offline output", QUESTIONS, EXAMPLES + "subject.json"),
        19: (
            "Offline check",
            QUESTIONS,
            EXAMPLES + "math.json",
            ROUTE + "config.domain.math.yaml",
        ),
        20: ("Offline output", QUESTIONS, EXAMPLES + "math.json"),
        21: (
            "Offline check",
            INSPECT,
            ROUTE + "paired_routes.py",
            ROUTE + "two-real.yaml",
        ),
        22: ("Offline output", INSPECT, ROUTES + "routed.json", ROUTES + "joined.json"),
        23: (
            "Example input",
            D3 + "run_first_decision.py",
            D3 + "paired.py",
            ROUTE + "paired_subjects.json",
        ),
        24: ("Offline check", INSPECT, ROUTES + "routed.json", ROUTES + "joined.json"),
        25: ("Offline output", INSPECT, ROUTES + "d3.json", ROUTES + "routed.json"),
        26: ("Offline check", EXAM, EXAMPLES + "tutors.json"),
        27: ("Offline output", EXAM, EXAMPLES + "tutors.json"),
        # Live repeats, including both independent CPU servers.
        28: ("Setup", CHECKOUT, LAUNCH),
        29: ("Live lab", LAUNCH, QUESTIONS, ROUTES + "off.yaml"),
        30: ("Live command", LAUNCH, QUESTIONS, ROUTES + "off.yaml"),
        31: ("Recorded output", EXAMPLES + "keywords.json", ROUTES + "off.yaml"),
        32: ("Setup", DOORS, LAUNCH, ROUTES + "semantic.yaml"),
        33: ("Live lab", LAUNCH, LEDGER, ROUTES + "exact.yaml"),
        34: ("Live lab", LAUNCH, LEDGER, ROUTES + "semantic.yaml"),
        35: ("Live lab", LAUNCH, ROUTE + "cache_trials.py", ROUTES + "relaxed.yaml"),
        36: ("Live lab", LAUNCH, UPDATE, EXAMPLES + "selective.yaml"),
        37: ("Setup", DOORS, ROUTE + "config.domain.yaml"),
        38: ("Live lab", LAUNCH, QUESTIONS, ROUTE + "config.domain.math.yaml"),
        39: (
            "Setup",
            DOORS,
            "chapters/02.md#give-b-a-second-reason",
            ROUTE + "two-real.yaml",
        ),
        40: ("Live lab", QWEN, ENGINES + "compat.py", ROUTE + "two-real.yaml"),
        41: ("Live lab", SMOL, ENGINES + "compat.py", ROUTE + "two-real.yaml"),
        42: ("Live command", QWEN, SMOL),
        43: ("Live lab", LAUNCH, ROUTE + "paired_routes.py", EXAM),
        44: ("Live command", TUTORS, ROUTE + "two-real.yaml", EXAM),
        45: (
            "Recorded output",
            EXAMPLES + "tutors.json",
            EXAM,
            ROUTE + "two-real.yaml",
        ),
        46: (
            "Live lab",
            POLICY + "decision-model-checkpoint-1-isolated-environment",
            D3 + "paired.py",
            ROUTES + "d3.json",
        ),
        47: ("Cleanup", LAUNCH, DOORS),
    },
}

TITLES = {
    0: {
        1: "Check router health on port 8080",
        3: "The direct Gemini test prompt",
        5: "Download the book and labs",
        6: "Read the recorded machine details",
        8: "Check your Docker client and engine",
        9: "Install the router CLI in isolation",
        11: "Validate the gateway configuration",
        13: "Preview the routes Envoy will use",
        14: "Identify the active Docker engine",
        15: "Check for existing containers and listeners",
        16: "Probe Gemini and start the gateway",
        17: "List local images and running services",
        20: "Inspect the destinations inside Envoy",
        22: "Inspect published ports and Docker networks",
        24: "Recheck the running router",
        25: "Ask Gemini through Envoy on 8899",
        27: "Read the saved reply and usage",
        29: "Trace one request across both logs",
        31: "Review the recorded backend outage",
        33: "Stop the local gateway stack",
    },
    1: {
        1: "Save the first turn through Envoy",
        2: "Validate and capture the response ID",
        4: "Check how the router initialized storage",
        6: "Check the key type and lifetime",
        8: "Read the stored turn from Redis",
        10: "Retrieve the reply through Envoy",
        12: "Ask Gemini using the previous ID",
        14: "Compare the saved Gemini replies",
        16: "Stop the gateway before local testing",
        17: "How the test handler chooses replies",
        18: "Read the recorded Docker port mappings",
        20: "Install the CLI for local replay",
        21: "Check the local replay environment",
        22: "Run seven requests against the handler",
        23: "Count backend visits in saved requests",
        27: "Compare configurations and preview the move",
        29: "Ask the running router for a plan",
        30: "Restart with the new management port",
        32: "Restore the port and stop services",
        33: "Compare the saved restart checks",
        35: "Compare the saved port with the active listener",
        37: "Compare invoices 17 and 18",
    },
    2: {
        1: "Two questions one digit apart",
        2: "The two entries in the ledger",
        4: "The first automatic routing request",
        5: "Route billing keywords to fixture A",
        6: "Connect fixture A to port 18001",
        7: "Check saved keyword routes and counters",
        9: "Compare four recorded invoice runs",
        12: "Inspect saved similarity scores and hits",
        14: "Review cached replies after the credit",
        16: "Disable reuse for billing questions",
        17: "Review routes before adding math",
        19: "Review routes after adding math",
        21: "Trace the recorded arithmetic request",
        23: "Give D3 three subject choices",
        24: "Compare recorded router and D3 decisions",
        26: "Grade the saved tutor answers",
        28: "Install the CLI for local routing",
        29: "Start the gateway and test keywords",
        30: "Check health and trace four deliveries",
        32: "Download the Vela embedding model",
        33: "Test three policies starting with 17",
        34: "Repeat semantic caching with 18 first",
        35: "Record cache hits at two thresholds",
        36: "Test five policies as totals change",
        37: "Download Vela and inspect subject labels",
        38: "Run both subject policies locally",
        39: "Check resources for two CPU servers",
        40: "Download and serve Qwen locally",
        41: "Download and serve SmolLM2 locally",
        42: "Check both local model endpoints",
        43: "Route and grade the live exam",
        44: "Trace the subtraction question by hand",
        46: "Classify the prompts with local D3",
        47: "Stop the local routing stack",
    },
}
