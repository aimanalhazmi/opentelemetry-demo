import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from fraud_detection_rule_based.detector import RuleBasedDetector

detector = RuleBasedDetector()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        record = json.loads(self.rfile.read(length))
        body = json.dumps(detector.score(record).toDict()).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    port = int(os.environ.get("PORT", "8000"))
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
