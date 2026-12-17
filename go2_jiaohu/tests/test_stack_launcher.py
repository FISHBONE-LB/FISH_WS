"""Verify repeated desktop launches without starting any child processes."""
import sys
from types import SimpleNamespace

from go2_ui.navigation import stack_launcher


def test_l1_monitor_persists_until_explicitly_enabled(monkeypatch):
    commands = []

    def start(command, cwd):
        commands.append(command)
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    managed = SimpleNamespace(start=start, owner_alive=lambda: True, close=lambda: None)
    supervisor = SimpleNamespace(ManagedChildren=lambda parent: managed,
                                 _parent_death_signal=lambda parent: None)
    monkeypatch.setitem(sys.modules, 'process_supervisor', supervisor)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(stack_launcher.signal, 'signal', lambda *args: None)
    monkeypatch.delenv('GO2_L1_NEAR_BRAKING', raising=False)
    for _ in range(2):
        assert stack_launcher.main() == 0
    monkeypatch.setenv('GO2_L1_NEAR_BRAKING', 'on')
    assert stack_launcher.main() == 0
    assert all('lidar_source:=unitree' in cmd for cmd in commands)
    assert ['unitree_near_monitor_only:=true' in cmd for cmd in commands] == [True, True, False]
