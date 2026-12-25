"""Prevent accidental live provider calls from the offline test suite."""
import socket

import pytest


@pytest.fixture(autouse=True)
def offline_tests(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Network access is disabled in unit tests; use synthetic fixtures.")
    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
