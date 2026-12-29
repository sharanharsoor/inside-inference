import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).with_name('redis_lab.py')
spec = importlib.util.spec_from_file_location('redis_lab_under_test', SOURCE)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
SECRET = 'SYNTHETIC_token-123'
CONFIG = '# synthetic only\nrequirepass ' + SECRET + '\n'
KEY = 'sr:response:resp_123-ABC_def'


class OfflineReaderTests(unittest.TestCase):
    def invoke(self, args, *, config=CONFIG, stdout='PONG\n', stderr='', rc=0,
               env=None, file_error=None, process_error=None):
        environment = {'SR_REDIS_CONFIG_FILE': '/synthetic/redis.conf', 'REDISCLI_AUTH': 'stale'} if env is None else env
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, environment, clear=True), \
             patch.object(Path, 'read_text', return_value=config, side_effect=file_error) as read, \
             patch.object(reader.subprocess, 'run', return_value=SimpleNamespace(stdout=stdout, stderr=stderr, returncode=rc), side_effect=process_error) as run, \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = reader.main(args)
        return result, out.getvalue(), err.getvalue(), read, run

    def test_ping_forwards_exact_environment_without_secret_in_argv(self):
        rc, out, err, read, run = self.invoke(['PING'])
        self.assertEqual((rc, out, err), (0, 'PONG\n', ''))
        argv = run.call_args.args[0]
        self.assertEqual(argv, ['docker', 'exec', '--env', 'REDISCLI_AUTH', reader.CONTAINER,
                                'redis-cli', '-e', '--raw', '-n', '0', 'PING'])
        self.assertFalse(any(SECRET in arg for arg in argv))
        self.assertEqual(run.call_args.kwargs['env']['REDISCLI_AUTH'], SECRET)
        self.assertEqual(run.call_args.kwargs['timeout'], 30)
        self.assertTrue(run.call_args.kwargs['capture_output'])
        self.assertTrue(run.call_args.kwargs['text'])
        self.assertNotIn('shell', run.call_args.kwargs)

    def test_supported_object_reads_are_restricted_to_exact_key(self):
        for command in ('TYPE', 'TTL', 'GET'):
            with self.subTest(command=command):
                rc, _, _, _, run = self.invoke([command, KEY], stdout='value\n')
                self.assertEqual(rc, 0)
                self.assertEqual(run.call_args.args[0][-2:], [command, KEY])

    def test_unsupported_commands_do_not_read_config_or_run_process(self):
        for command in ('SET', 'DEL', 'CONFIG', 'EVAL', 'SCAN', 'FLUSHALL'):
            with self.subTest(command=command):
                rc, _, _, read, run = self.invoke([command, KEY])
                self.assertNotEqual(rc, 0)
                read.assert_not_called()
                run.assert_not_called()

    def test_invalid_or_missing_keys_fail_before_config(self):
        for args in (['GET'], ['GET', 'sr:response:*'], ['TYPE', 'other:resp_123'],
                     ['TTL', 'sr:response:resp_'], ['GET', KEY + '\n'], ['PING', KEY]):
            with self.subTest(args=args):
                rc, _, _, read, run = self.invoke(args)
                self.assertNotEqual(rc, 0)
                read.assert_not_called()
                run.assert_not_called()

    def test_missing_source_fails_closed(self):
        rc, _, _, read, run = self.invoke(['PING'], env={})
        self.assertNotEqual(rc, 0)
        read.assert_not_called()
        run.assert_not_called()

    def test_config_format_is_strict_and_not_echoed(self):
        bad = ('', '# comment only', 'requirepass', 'requirepass "' + SECRET + '"',
               'requirepass has spaces', CONFIG + CONFIG, CONFIG + 'port 6379\n',
               'requirepass ' + SECRET + '$\n')
        for config in bad:
            with self.subTest(config_index=bad.index(config)):
                rc, out, err, _, run = self.invoke(['PING'], config=config)
                self.assertNotEqual(rc, 0)
                self.assertNotIn(SECRET, out + err)
                run.assert_not_called()

    def test_comments_and_blank_lines_are_accepted(self):
        rc, _, _, _, run = self.invoke(['PING'], config='\n  # note\n\trequirepass ' + SECRET + '\n\n')
        self.assertEqual(rc, 0)
        self.assertEqual(run.call_args.kwargs['env']['REDISCLI_AUTH'], SECRET)

    def test_file_failures_are_generic(self):
        for error in (FileNotFoundError(SECRET), PermissionError(SECRET),
                      IsADirectoryError(SECRET), UnicodeError(SECRET), ValueError(SECRET)):
            with self.subTest(error=type(error).__name__):
                rc, out, err, _, run = self.invoke(['PING'], file_error=error)
                self.assertNotEqual(rc, 0)
                self.assertNotIn(SECRET, out + err)
                self.assertNotIn('Traceback', err)
                run.assert_not_called()

    def test_stdout_and_stderr_are_redacted_and_nonzero_preserved(self):
        rc, out, err, _, _ = self.invoke(['GET', KEY], stdout='value ' + SECRET,
                                       stderr='failure ' + SECRET, rc=7)
        self.assertEqual(rc, 7)
        self.assertNotIn(SECRET, out + err)
        self.assertIn('[redacted]', out)
        self.assertIn('[redacted]', err)

    def test_ping_rejects_unexpected_success_output(self):
        for output in ('', 'NOAUTH Authentication required.\n', 'PONG\nextra\n'):
            with self.subTest(output=output):
                self.assertNotEqual(self.invoke(['PING'], stdout=output)[0], 0)

    def test_ping_nonzero_cannot_be_overridden_by_pong(self):
        self.assertEqual(self.invoke(['PING'], stdout='PONG\n', rc=5)[0], 5)

    def test_process_timeout_does_not_echo_captured_secret(self):
        error = subprocess.TimeoutExpired(['synthetic'], 30, output=SECRET, stderr=SECRET)
        rc, out, err, _, _ = self.invoke(['PING'], process_error=error)
        self.assertEqual(rc, 124)
        self.assertNotIn(SECRET, out + err)

    def test_process_start_failure_is_generic(self):
        rc, out, err, _, _ = self.invoke(['PING'], process_error=OSError(SECRET))
        self.assertEqual(rc, 127)
        self.assertNotIn(SECRET, out + err)

    def test_import_has_no_credential_or_process_side_effect(self):
        fresh = importlib.util.module_from_spec(spec)
        with patch.object(Path, 'read_text') as read, patch.object(subprocess, 'run') as run:
            spec.loader.exec_module(fresh)
        read.assert_not_called()
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
