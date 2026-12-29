"""Render the guided Phase 1 application's current port map.

Writes only sibling Mermaid, SVG and PNG artifacts. The observations supplied
by the learner are inputs to the drawing, not operations performed by this
script. No Docker, API, model or credential access occurs here.
"""

from build_story_figures import Figure, BLUE, GREEN, INK, LINE, MUTED, PALE_BLUE, PALE_NEUTRAL


def node(figure, x, y, width, height, title, body, fill=PALE_BLUE):
    figure.rect(x, y, width, height, fill)
    figure.text(x + width / 2, y + 23, title, 32, INK, "middle")
    figure.text(x + width / 2, y + 80, body, 27, MUTED, "middle")


def main():
    f = Figure(1600, 1460, "Your current lab: listeners and outgoing connections",
               "A client connects to Envoy through host publication 8899, Envoy initiates connections to Router ExtProc 50051 and Gemini HTTPS 443, and an operator connects to Router management through host publication 9080. Router metrics 9190 and ExtProc 50051 are published. The Redis 6379 path is an earlier observation, not a fresh post-recreation storage check. Outgoing source ports are automatic and unmeasured; replies reuse existing connections.")
    f.text(50, 35, "Your current lab: listeners and outgoing connections", 40)
    f.text(50, 105, "CLI/Router v0.4.0, Envoy design. Arrows point to destination listeners.", 29, MUTED)
    f.text(50, 153, "e is a generic source-port placeholder; different connections can use different ports.", 27, MUTED)
    f.text(50, 220, "On your Mac", 30, BLUE)
    f.text(750, 220, "Container listeners", 30, BLUE)
    f.text(1230, 220, "External service", 30, BLUE)

    node(f, 50, 290, 470, 155, "Client", "source e → 127.0.0.1:8899")
    node(f, 750, 290, 400, 155, "Envoy", "listens on 8899\noutgoing source: e")
    node(f, 1230, 290, 320, 155, "Gemini", "HTTPS listener 443")
    f.line([(520, 365), (750, 365)], BLUE, 3, True)
    f.text(635, 300, "8899 → 8899", 27, BLUE, "middle")
    f.text(635, 404, "host → container", 26, MUTED, "middle")
    f.line([(1150, 365), (1230, 365)], BLUE, 3, True)
    f.text(1190, 490, "e → 443", 27, BLUE, "middle")

    node(f, 50, 680, 470, 155, "You / administration client", "source e → 127.0.0.1:9080")
    node(f, 750, 650, 400, 290, "Semantic Router", "Management: 9080\nExtProc: 50051\nMetrics: 9190\noutgoing source: e")
    f.line([(520, 755), (750, 755)], BLUE, 3, True)
    f.text(635, 690, "9080 → 9080", 27, BLUE, "middle")
    f.text(635, 795, "host → container", 26, MUTED, "middle")
    f.line([(845, 445), (845, 650)], BLUE, 3, True)
    f.text(880, 535, "e → 50051\nvia container DNS", 28, BLUE)

    f.text(50, 900, "Also published on the Mac", 29)
    f.text(50, 955, "127.0.0.1:50051 → Router:50051", 27, MUTED)
    f.text(50, 998, "127.0.0.1:9190 → Router:9190", 27, MUTED)
    f.text(50, 1041, "Metrics publication observed; endpoint not probed.", 26, MUTED)
    f.text(50, 1110, "Earlier Redis publication only:", 28, MUTED)
    f.text(50, 1155, "127.0.0.1:6379 → Redis:6379", 27, MUTED)

    node(f, 750, 1080, 400, 125, "Redis", "listener 6379, earlier check", PALE_NEUTRAL)
    f.line([(845, 940), (845, 1080)], MUTED, 3, True, True)
    f.text(900, 975, "e → 6379\nResponses storage only", 27, MUTED)

    f.line([(50, 1250), (1550, 1250)], LINE, 2)
    f.text(50, 1290, "v0.4.0 Envoy lab, 3 Dec 2026: chat 8899 and management 9080 returned HTTP 200.", 29, INK)
    f.text(50, 1340, "Dashed Redis path: earlier storage evidence, not rechecked after the latest recreation.", 27, MUTED)
    f.text(50, 1390, "Replies reuse established connections. There is no separate response port.", 27, MUTED)
    f.save("current-port-map", """
%% CLI/Router v0.4.0 legacy Envoy design, learner observations dated 3 December 2026.
flowchart TB
    subgraph HOST[On the Mac]
        C[Client: automatic source port e]
        O[Administration client: automatic source port e]
        P8899[127.0.0.1:8899 publication]
        P9080[127.0.0.1:9080 publication]
        P50051[127.0.0.1:50051 publication]
        P9190[127.0.0.1:9190 publication, endpoint not probed]
        P6379[Earlier publication only: 127.0.0.1:6379]
    end
    subgraph CONTAINERS[Container listeners]
        E[Envoy: listener 8899, outgoing source e]
        R[Router: management9080, ExtProc50051, metrics9190, outgoing source e]
        D[Redis: listener6379, earlier storage check]
    end
    G[Gemini: HTTPS listener443]
    C --> P8899 -->|host8899 to container8899| E
    O --> P9080 -->|host9080 to container9080| R
    P50051 -->|host50051 to container50051| R
    P9190 -->|host9190 to container9190| R
    E -->|source e to destination50051 via container DNS| R
    E -->|source e to destination443| G
    R -.->|source e to destination6379, Responses storage only| D
    P6379 -.->|earlier publication, not a fresh connectivity test| D
    NOTE[Arrows show initiation. Replies reuse established connections. e is a generic source-port placeholder; different connections can use different values. Actual source ports were not measured.]
""")


if __name__ == "__main__":
    main()
