"""One-click loopback server for the measured demo."""

import argparse
import functools
import http.server
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / 'demo'))
    with http.server.ThreadingHTTPServer(('127.0.0.1', args.port), handler) as httpd:
        url = f'http://127.0.0.1:{httpd.server_port}/'
        print(f'Neural Temporal Denoising · {url}', flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
