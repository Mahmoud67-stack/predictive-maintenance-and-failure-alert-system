# Predictive Maintenance and Failure Alert System

Train a machine-failure scorer on UCI's synthetic AI4I equipment readings. The last 20% of rows are held out for reporting. The preceding 20% choose an alert threshold under a validation alert-volume budget. Identifiers, machine type, and failure-mode labels are excluded from the predictors. The reported test alert rate can exceed the validation budget.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python maintenance.py --output maintenance.joblib --alert-budget 0.08
$env:MAINTENANCE_MODEL = "maintenance.joblib"
python -m uvicorn app:app --host 127.0.0.1 --port 8080
```

POST a JSON object with `air_temperature` and `process_temperature` in kelvin, `rpm`, `torque` in Nm, and `tool_wear` in minutes to `/alert`. Use only model files produced by the training script. Serialized model loading is unsafe for untrusted artifacts.

The alert score is a random-forest score. Sensor anomalies use training medians and median absolute deviations. The median-replacement score changes illustrate how an individual prediction varies when one reading changes. They are local sensitivity measures and do not establish causes. This is a synthetic benchmark demonstration for inspection workflows, not an equipment safety system.

For an optional local neural baseline, install PyTorch using its CPU installation instructions and
run `python torch_benchmark.py`. It evaluates average precision on the same held-out rows as the
forest. The API always serves the explicitly trained forest artifact.

The [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C) is downloaded from the UCI Machine Learning Repository and is licensed under CC BY 4.0. The model and raw dataset are generated locally and excluded from the repository.
