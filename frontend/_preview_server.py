"""轻量预览服务器，将 /static/ 映射到当前目录。"""
import http.server
import os

PORT = 8080
DIR = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIR, **kwargs)

    def translate_path(self, path):
        # /static/css/style.css -> css/style.css
        if path.startswith("/static/"):
            path = path[len("/static"):]
        return super().translate_path(path)


print(f"Preview: http://localhost:{PORT}")
http.server.HTTPServer(("", PORT), Handler).serve_forever()
