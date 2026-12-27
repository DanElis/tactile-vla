import pytest

from vtla_touch import config


@pytest.fixture(scope="session")
def cfg():
    small = ["dataset.train_objects=12", "dataset.train_episodes=6", "dataset.val_objects=6",
             "dataset.val_episodes=4", "dataset.test_objects=8", "dataset.test_episodes=4"]
    return config.load(overrides=small)
