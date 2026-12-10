"""FastAPI entry point for FraudGuard prediction."""

from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, HTTPException, Request

from src.inference import InvalidFeatures, Scorer, Transaction


def create_app(model_run=None):
    @asynccontextmanager
    async def lifespan(app):
        run = model_run or os.environ.get("FRAUDGUARD_MODEL_RUN")
        if not run:
            raise RuntimeError("Set FRAUDGUARD_MODEL_RUN to the directory of a saved model or selection.")
        app.state.scorer = Scorer(run)
        yield

    app = FastAPI(title="FraudGuard AI", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ready"}

    @app.get("/model")
    def model(request: Request):
        return request.app.state.scorer.describe()

    @app.post("/predict")
    def predict(transaction: Transaction, request: Request):
        try:
            return request.app.state.scorer.predict(transaction)
        except InvalidFeatures as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = create_app()
