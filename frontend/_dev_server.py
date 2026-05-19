"""Minimal dev server that mimics the backend static file routing."""
import http.server
import os
import sys

PORT = 8080
FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=FRONTEND_DIR, **kwargs)

    def do_GET(self):
        # /static/* -> serve from frontend root
        if self.path.startswith("/static/"):
            self.path = self.path[len("/static"):]  # strip /static prefix
        elif self.path == "/" or not os.path.exists(os.path.join(FRONTEND_DIR, self.path.lstrip("/"))):
            self.path = "/index.html"
        return super().do_GET()


if __name__ == "__main__":
    with http.server.HTTPServer(("0.0.0.0", PORT), Handler) as httpd:
        print(f"Dev server running at http://localhost:{PORT}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
