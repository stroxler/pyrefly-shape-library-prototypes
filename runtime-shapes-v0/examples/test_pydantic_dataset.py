import json

import numpy as np
import pytest
from pydantic import ValidationError

from .pydantic_dataset import WeightedDataset, summarize


def test_valid_json_round_trips_through_the_model():
    payload = '{"samples": [[1, 2], [3, 6], [5, 10]], "weights": [1, 2, 1]}'
    dataset = WeightedDataset.model_validate_json(payload)
    assert dataset.samples.shape == (3, 2) and dataset.samples.dtype == np.dtype(
        np.float64
    )
    np.testing.assert_array_equal(summarize(dataset), [3, 6])
    assert json.loads(dataset.model_dump_json()) == json.loads(payload)


def test_json_array_fields_have_shared_shape_parameters():
    payload = '{"samples": [[1, 2], [3, 6], [5, 10]], "weights": [1, 2]}'
    with pytest.raises(
        ValidationError, match="dimension Samples was 3, got 2"
    ) as error:
        WeightedDataset.model_validate_json(payload)
    assert error.value.errors()[0]["loc"] == ("weights",)


def test_model_subclass_retains_the_declaring_model_contract():
    class TaggedDataset(WeightedDataset):
        name: str = "demo"

    model = TaggedDataset(samples=[[1], [2]], weights=[1, 1])
    assert model.samples.shape == (2, 1)
    with pytest.raises(ValidationError, match="dimension Samples was 2, got 1"):
        TaggedDataset(samples=[[1], [2]], weights=[1])


def test_does_not_silently_coerce_ndarray_dtypes():
    with pytest.raises(
        ValidationError, match="samples: expected dtype float64, got int64"
    ):
        WeightedDataset(samples=np.ones((3, 1), dtype=np.int64), weights=np.ones(3))
