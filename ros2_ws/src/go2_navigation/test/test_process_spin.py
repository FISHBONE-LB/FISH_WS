"""Exit requests must drain the executor without hiding live ROS failures."""
import signal
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from go2_navigation.runtime_guard import spin_with_signals


class ProcessSpinTests(unittest.TestCase):
    def test_signal_requests_exit_and_restores_handlers(self):
        node=SimpleNamespace(context=SimpleNamespace(ok=lambda:True))
        original=signal.getsignal(signal.SIGINT)
        def spin(*args,**kwargs):
            signal.getsignal(signal.SIGINT)(signal.SIGINT,None)
        with patch('rclpy.spin_once',side_effect=spin) as polling:
            spin_with_signals(node)
        self.assertEqual(polling.call_count,1)
        self.assertEqual(signal.getsignal(signal.SIGINT),original)

    def test_live_receive_failure_propagates_and_restores_handlers(self):
        node=SimpleNamespace(context=SimpleNamespace(ok=lambda:True))
        original=signal.getsignal(signal.SIGTERM)
        with patch('rclpy.spin_once',side_effect=RuntimeError('receive failure')):
            with self.assertRaisesRegex(RuntimeError,'receive failure'):
                spin_with_signals(node)
        self.assertEqual(signal.getsignal(signal.SIGTERM),original)
