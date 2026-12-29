"""Trace the pinned full-attention component inside the isolated server.

The macOS spawn children import this file under __mp_main__. Keep their
instrumentation outside the main guard and server launch inside it.
"""

import os
import sys


def instrument():
    from sglang.srt.mem_cache.unified_cache.components.full import FullComponent

    original = FullComponent.evict_component

    def watch(self, node, *args, **kwargs):
        result = original(self, node, *args, **kwargs)
        print(f"CHAPTER6 device_slots={result[0]} host_slots={result[1]}", flush=True)
        return result

    FullComponent.evict_component = watch


if __name__ in ("__main__", "__mp_main__"):
    instrument()

if __name__ == "__main__":
    from sglang.launch_server import (
        kill_process_tree,
        load_plugins,
        prepare_server_args,
        run_server,
    )

    load_plugins()
    settings = prepare_server_args(sys.argv[1:])
    try:
        run_server(settings)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
