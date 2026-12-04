import pytest

from feature_pipeline.application import training_service
from feature_pipeline.infrastructure import training_repository as repo
from feature_pipeline.infrastructure.database import get_connection


@pytest.fixture
def conn(tmp_path):
    connection = get_connection(str(tmp_path / "test.db"))
    yield connection
    connection.close()


def _run(conn, status):
    run_id = repo.create_training_run(
        conn, dataset_run_id="d", kind="train", pid=1, log_path="/tmp/l", config={}
    )
    if status != "running":
        repo.update_training_run_status(conn, run_id, status)
    return run_id


def test_verdict_is_stored_and_read_back(conn):
    run_id = _run(conn, "completed")
    training_service.save_verdict(conn, run_id, rating=4, best_step=900, tags=["rigid"], note=" ok ")
    run = repo.get_training_run(conn, run_id)
    assert run.verdict == {"rating": 4, "best_step": 900, "tags": ["rigid"], "note": "ok"}


def test_status_change_does_not_erase_the_verdict(conn):
    run_id = _run(conn, "completed")
    training_service.save_verdict(conn, run_id, rating=5, best_step=None)
    repo.update_training_run_status(conn, run_id, "completed")
    assert repo.get_training_run(conn, run_id).verdict["rating"] == 5


def test_running_run_cannot_be_judged(conn):
    with pytest.raises(ValueError, match="still training"):
        training_service.save_verdict(conn, _run(conn, "running"), rating=3, best_step=None)


def test_clear_verdict(conn):
    run_id = _run(conn, "stopped")
    training_service.save_verdict(conn, run_id, rating=2, best_step=0)
    training_service.clear_verdict(conn, run_id)
    assert repo.get_training_run(conn, run_id).verdict == {}
