import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

os.environ['VOICEINPUT_HOME'] = tempfile.mkdtemp(prefix='voiceinput-test-')
import numpy as np
import app

class RuntimeTest(unittest.TestCase):
    def test_cpu_fallback_when_cuda_fails_during_iteration(self):
        class GPU:
            def transcribe(self, *a, **k):
                def segments():
                    raise RuntimeError('missing cublas64_12.dll')
                    yield
                return segments(), None
        class CPU:
            def transcribe(self, *a, **k):
                return [SimpleNamespace(text=' проверка ')], None
        r = app.Recognizer()
        r.model, r.name, r.device, r.compute = GPU(), 'small', 'GPU', 'float16'
        with patch('faster_whisper.WhisperModel', return_value=CPU()) as factory:
            self.assertEqual(r.transcribe(np.ones(16000,dtype=np.float32), 'ru'), 'проверка')
            self.assertEqual(r.device, 'CPU')
            self.assertEqual(factory.call_args.kwargs['device'], 'cpu')

if __name__ == '__main__': unittest.main()
