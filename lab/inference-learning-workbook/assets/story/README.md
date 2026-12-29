# Connected learning figures

These are illustrations for the shared support-assistant story in Phases 0 and
1. They contain generic roles and no credential values. The dated port map uses
learner-supplied observations; the drawings are not screenshots, packet captures
or new assistant-run service checks.

- `learning-story`: the reader moves from a system passport, to one operated
  request, to later routing choices and engine internals. Highlighting the first
  two chapters identifies the starting point, not completed experiments.
- `evidence-ladder`: every command answers a bounded question. Package presence,
  process state, management health, generation and retention require distinct
  observations. Passing one checkpoint does not prove the next.
- `three-question-paths`: a synthesis of the legacy Envoy model path, Docker
  startup and separate Router administration. It is most useful after those
  roles have been introduced individually. It does not imply that every request
  traverses the management listener or that the management route must bypass a
  proxy in every deployment.

- `current-port-map`: the v0.4.0 Envoy lab on 3 December 2026 after management
  moved to 9080 while a real chat still succeeded through 8899. It distinguishes
  host publications, destination listeners and automatically allocated source
  ports. Internal ExtProc uses container DNS, and replies reuse established
  connections/streams. Redis observations precede the latest Router recreation;
  metrics publication is not an HTTP endpoint test. The map omits bootstrap
  downloads and the launcher's direct Gemini preflight.

Each figure has an editable `.mmd` description plus `.svg` and `.png` exports.
The original generator is `build_story_figures.py`; the port map's generator is
`build_current_port_map.py`, which reuses its drawing utility. They use Pillow
and the system Arial font, write only sibling artifacts, and perform SVG XML
and text-bound checks.
Run it from any directory when authoring figures. It does not operate the lab.

All four PNGs were visually inspected after generation. The source and exported
labels avoid unexplained stack names so they can be reused in later articles.
