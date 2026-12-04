import pytest

from feature_pipeline.infrastructure import embedding_repository as repo
from feature_pipeline.infrastructure.database import get_connection


@pytest.fixture
def conn(tmp_path):
    connection = get_connection(str(tmp_path / "t.db"))
    connection.execute("PRAGMA foreign_keys = OFF")  # samples need a whole run; not under test here
    yield connection
    connection.close()


def test_round_trip_keeps_the_vector(conn):
    repo.save(conn, {"a": ("k1", [0.5, -1.0, 2.0])})
    assert repo.load_current(conn, {"a": "k1"}) == {"a": [0.5, -1.0, 2.0]}


def test_changed_pixels_make_the_vector_stale(conn):
    repo.save(conn, {"a": ("k1", [1.0, 2.0])})
    assert repo.load_current(conn, {"a": "rotated"}) == {}


def test_other_model_tag_is_stale(conn, monkeypatch):
    repo.save(conn, {"a": ("k1", [1.0, 2.0])})
    monkeypatch.setattr(repo, "MODEL_TAG", "next-recipe")
    assert repo.load_current(conn, {"a": "k1"}) == {}


def test_save_replaces_and_unknown_ids_are_absent(conn):
    repo.save(conn, {"a": ("k1", [1.0])})
    repo.save(conn, {"a": ("k2", [9.0])})
    assert repo.load_current(conn, {"a": "k2", "b": "x"}) == {"a": [9.0]}
