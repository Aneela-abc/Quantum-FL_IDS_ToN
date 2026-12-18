# No Flask required: python dashboard/server.py, then open http://localhost:8000
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import os
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
print('Dashboard: http://localhost:8000')
ThreadingHTTPServer(('127.0.0.1',8000),SimpleHTTPRequestHandler).serve_forever()
