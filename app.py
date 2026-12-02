import math
import os
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI
from maintenance import FEATURES, evaluate_reading
from pydantic import BaseModel, ConfigDict, field_validator


@asynccontextmanager
async def lifespan(service):
    service.state.artifact = joblib.load(os.environ["MAINTENANCE_MODEL"])
    yield


app = FastAPI(title="Machine Failure Alerts", lifespan=lifespan)


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    air_temperature: float
    process_temperature: float
    rpm: float
    torque: float
    tool_wear: float

    @field_validator("*")
    @classmethod
    def finite(cls, value):
        if not math.isfinite(value):
            raise ValueError("reading must be finite")
        return value


@app.get("/health")
def health():
    return {"status": "ready"}


@app.post("/alert")
def alert(reading: Reading):
    readings = [getattr(reading, name) for name in FEATURES]
    return evaluate_reading(app.state.artifact, readings)
