import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from app import app
from fastapi.testclient import TestClient
from maintenance import fit


class ApiTests(unittest.TestCase):
    def test_alert_and_invalid_input(self):
        readings = [[300, 310, 1500, 40, float(i % 20)] for i in range(200)]
        labels = [int(row[-1] > 12) for row in readings]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "maintenance.joblib"
            joblib.dump(fit(readings, labels, alert_budget=0.4), path)
            with (
                patch.dict("os.environ", {"MAINTENANCE_MODEL": str(path)}),
                TestClient(app) as client,
            ):
                self.assertEqual(client.get("/health").json(), {"status": "ready"})
                row = {
                    "air_temperature": 300,
                    "process_temperature": 310,
                    "rpm": 1500,
                    "torque": 40,
                    "tool_wear": 10000,
                }
                response = client.post("/alert", json=row)
                self.assertEqual(response.status_code, 200)
                self.assertIn("tool_wear", response.json()["sensor_anomalies"])
                self.assertEqual(client.post("/alert", json={"rpm": 0}).status_code, 422)
