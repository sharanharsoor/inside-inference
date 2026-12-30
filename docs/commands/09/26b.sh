python3 -m venv "$RUN/stream-reader" &&
"$RUN/stream-reader/bin/python" -m pip install 'openai==3.72.0' &&
"$RUN/stream-reader/bin/python" -B tools/stream_endings.py --sdk
