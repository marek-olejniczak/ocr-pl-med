"""Start Marek's corrector service so other containers can reach it.

`ocr-postprocess serve` listens only on 127.0.0.1, which inside a container
means "nobody else". This runs the same request handler on all addresses of
the container. The port is published to no one: only the app container uses it.
"""

from http.server import ThreadingHTTPServer

from ocr_postprocess import server

PORT = 5056

server.corrector()  # load now (~1.5 s), not on the first request
print(f"ocr-postprocess: listening on 0.0.0.0:{PORT}", flush=True)
ThreadingHTTPServer(("0.0.0.0", PORT), server.Handler).serve_forever()
