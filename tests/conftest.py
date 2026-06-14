"""Shared fixtures.

The API tests run against a tiny synthetic model trained into a temp directory, so the
suite is hermetic: it needs neither the downloaded dataset nor a pre-trained artifact.
A separate integration test exercises the real model when it is present.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from classifier.data import Dataset, Document
from classifier.pipeline import TrainConfig, train

_SPACE = [
    "NASA launched a rocket toward Mars orbit this morning.",
    "The telescope captured a distant galaxy beyond the solar system.",
    "Astronauts aboard the station observed a passing comet.",
    "The probe entered orbit around the gas giant after a long voyage.",
    "Scientists detected cosmic radiation from a nearby supernova.",
    "The lunar lander touched down near the southern crater rim.",
    "A new satellite will map the asteroid belt next year.",
    "The spacecraft transmitted images of the planet's rings.",
]
_FOOD = [
    "The chef simmered the tomato sauce with fresh basil and garlic.",
    "This bakery sells sourdough bread and buttery croissants daily.",
    "Roast the vegetables with olive oil, salt, and rosemary.",
    "The restaurant served grilled salmon with a lemon butter glaze.",
    "Whisk the eggs and sugar before folding in the flour.",
    "A bowl of spicy noodle soup warmed the cold evening.",
    "The recipe calls for two cups of diced onions and peppers.",
    "They tasted aged cheese paired with a glass of red wine.",
]
_SPORT = [
    "The striker scored a late goal to win the football match.",
    "Her serve dominated the final set of the tennis championship.",
    "The marathon runner set a personal best at the finish line.",
    "The team clinched the title after a thrilling overtime period.",
    "He sprinted past defenders and dunked the basketball.",
    "The boxer landed a decisive punch in the third round.",
    "Cyclists raced through the mountain stage of the tour.",
    "The pitcher threw a no-hitter in front of a packed stadium.",
]


@pytest.fixture(scope="session")
def mini_model_path(tmp_path_factory) -> str:
    docs = []
    for label, texts in (("space", _SPACE), ("food", _FOOD), ("sport", _SPORT)):
        for i, t in enumerate(texts):
            docs.append(Document(text=t, label=label, source=f"{label}/{i}.txt"))
    dataset = Dataset(documents=docs)
    path = tmp_path_factory.mktemp("model") / "mini.joblib"
    train(config=TrainConfig(min_df=1, test_size=0.25), dataset=dataset, model_path=path)
    return str(path)


@pytest.fixture()
def client(mini_model_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", mini_model_path)
    monkeypatch.setenv("CLASSIFIER_MODEL_BACKEND", "tfidf")
    monkeypatch.setenv("CLASSIFIER_MAX_DOCUMENT_BYTES", "2000")
    monkeypatch.setenv("CLASSIFIER_LOG_JSON", "false")
    from classifier.api.app import create_app
    from classifier.api.settings import Settings

    app = create_app(Settings())
    with TestClient(app) as c:
        yield c
