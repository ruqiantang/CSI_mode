"""Opt-in gates for tests that execute backward passes or optimizer updates."""

import os

import pytest
import torch


def pytest_addoption(parser):
    parser.addoption(
        "--run-training-integration",
        action="store_true",
        default=False,
        help="run backward/optimizer tests; also requires WIFO_CONFIRM_RENTED_GPU=1 and CUDA",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "training_integration: executes backward, train_epoch or optimizer.step; rented GPU only",
    )


def pytest_collection_modifyitems(config, items):
    authorized = (
        config.getoption("--run-training-integration")
        and os.environ.get("WIFO_CONFIRM_RENTED_GPU") == "1"
        and torch.cuda.is_available()
    )
    if authorized:
        return
    reason = (
        "training integration tests are disabled by default; on a rented CUDA GPU, "
        "set WIFO_CONFIRM_RENTED_GPU=1 and pass --run-training-integration"
    )
    for item in items:
        if item.get_closest_marker("training_integration") is not None:
            item.add_marker(pytest.mark.skip(reason=reason))
