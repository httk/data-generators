"""A missing optional dependency cannot turn a release check into a pass."""

import builtins

from data_generators import validate_sqlar_twins


def test_sqlar_gate_fails_if_loader_is_unavailable(monkeypatch, capsys):
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == 'httk.core.dataset_loader':
            raise ImportError('SQLar extra unavailable')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', importing)
    assert validate_sqlar_twins.main() == 1
    assert 'FAIL:' in capsys.readouterr().out
