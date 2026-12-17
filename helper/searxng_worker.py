"""Run SearXNG in its own Python environment until HikariLM closes the pipe."""

import logging
import sys
import threading
from pathlib import Path


def main() -> None:
    from searx.webapp import app
    from werkzeug.serving import make_server

    # Upstream HTTP warnings include search URLs and therefore the query text.
    logging.getLogger("searx.network").setLevel(logging.ERROR)
    server = make_server("127.0.0.1", 0, app, threaded=True)

    def wait_for_parent() -> None:
        sys.stdin.buffer.read(1)
        server.shutdown()

    threading.Thread(target=wait_for_parent, daemon=True).start()
    port_file = Path(sys.argv[1])
    ready = port_file.with_suffix(".tmp")
    ready.write_text(str(server.server_port))
    ready.replace(port_file)
    server.serve_forever()


if __name__ == "__main__":
    main()
