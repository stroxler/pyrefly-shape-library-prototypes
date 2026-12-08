"""One shape-bearing request model supplies both validation and test data."""

from fastapi import FastAPI

from .pydantic_dataset import WeightedDataset, summarize

app = FastAPI(title="Shaped statistics")


@app.post("/summary")
def summary(dataset: WeightedDataset) -> list[float]:
    return summarize(dataset).tolist()
