"""Stepped load test for one endpoint slot: 1 -> 5 -> 10 -> 25 -> 50 users.

Each user sends one real test row twice a second, so 50 users offer about 100 req/s.
Every request is written to LOAD_CSV (elapsed s, users, ms, ok, status) and
scripts/load_report.py turns that into per-stage latency, throughput and errors.

  SCORING_URI, SCORING_KEY, DEPLOYMENT, LIVE_SAMPLE   as for the integration tests
  LOAD_CSV        output path (default load_requests.csv)
  STAGES          comma-separated user counts (default 1,5,10,25,50)
  STAGE_SECONDS   seconds per stage (default 60)

  locust -f tests/load/locustfile.py --headless --only-summary
"""

import csv
import json
import os
import random
import time
from urllib.parse import urlsplit

from locust import HttpUser, LoadTestShape, constant_throughput, events, task

URI = urlsplit(os.environ["SCORING_URI"])
KEY = os.environ.get("SCORING_KEY")
SLOT = os.environ.get("DEPLOYMENT")
STAGES = [int(u) for u in os.environ.get("STAGES", "1,5,10,25,50").split(",")]
STAGE_SECONDS = int(os.environ.get("STAGE_SECONDS", "60"))

with open(os.environ["LIVE_SAMPLE"]) as fh:
    _sample = json.load(fh)
BODIES = [
    json.dumps({"input_data": {"columns": _sample["columns"], "data": [row]}})
    for row in _sample["data"]
]
HEADERS = {"Content-Type": "application/json"}
if KEY:
    HEADERS["Authorization"] = f"Bearer {KEY}"
if SLOT:
    HEADERS["azureml-model-deployment"] = SLOT

_out = open(os.environ.get("LOAD_CSV", "load_requests.csv"), "w", newline="")
_writer = csv.writer(_out)
_writer.writerow(["elapsed_s", "users", "ms", "ok", "status"])
_state = {"env": None, "t0": None}


@events.init.add_listener
def _on_init(environment, **_):
    _state["env"] = environment


@events.request.add_listener
def _on_request(response_time, response, exception, **_):
    if _state["t0"] is None:
        _state["t0"] = time.time()
    runner = _state["env"].runner if _state["env"] else None
    status = getattr(response, "status_code", 0) or 0
    _writer.writerow(
        [
            round(time.time() - _state["t0"], 3),
            runner.user_count if runner else 0,
            round(response_time, 2),
            int(exception is None),
            status,
        ]
    )


@events.quitting.add_listener
def _on_quit(**_):
    _out.close()


class Scorer(HttpUser):
    host = f"{URI.scheme}://{URI.netloc}"
    wait_time = constant_throughput(2)

    @task
    def score(self):
        with self.client.post(
            URI.path, data=random.choice(BODIES), headers=HEADERS, name="score",
            catch_response=True, timeout=10,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")


class Steps(LoadTestShape):
    def tick(self):
        stage = int(self.get_run_time() // STAGE_SECONDS)
        if stage >= len(STAGES):
            return None
        return STAGES[stage], 50
