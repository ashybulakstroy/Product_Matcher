"""Persistent, isolated DirectML features + CPU box decoding for PicoDet."""
import hashlib
import json
import queue
import subprocess
import sys
import threading
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / '.venv/grid-directml'
MODELS = ROOT / 'models/directml'
SHAPE = (1, 3, 800, 608)


def _models():
    import onnxruntime as ort
    if 'DmlExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('DirectML unavailable')
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    opts.log_severity_level = 3
    features = ort.InferenceSession(str(MODELS/'features.onnx'), opts,
                                    providers=[('DmlExecutionProvider', {'device_id': 0}),
                                               'CPUExecutionProvider'])
    features.disable_fallback()
    if features.get_providers()[0] != 'DmlExecutionProvider':
        raise RuntimeError('DirectML initialization failed')
    boxes = ort.InferenceSession(str(MODELS/'boxes.onnx'), opts, providers=['CPUExecutionProvider'])
    heads = [v.name for v in features.get_outputs()]
    return features, boxes, heads


def _infer(models, image, scale):
    features, boxes, heads = models
    values = features.run(None, {'image': image})
    pred, count = boxes.run(None, dict(zip(heads, values), scale_factor=scale))
    return pred[:int(count[0])]


def _validated(pred):
    selected = pred[(pred[:,0]==0) & (pred[:,1]>=.5)]
    if not np.isfinite(pred).all() or np.any(selected[:,4:6] <= selected[:,2:4]):
        raise ValueError('Invalid PicoDet bounds')
    return pred, [len(pred)]


def _worker(name):
    sys.path.insert(0, str(RUNTIME))
    models = _models()
    memory = SharedMemory(name=name)
    image = np.ndarray(SHAPE, dtype=np.float32, buffer=memory.buf)
    try:
        for line in sys.stdin:
            scale = np.asarray(json.loads(line), np.float32)
            pred = _infer(models, image, scale)
            print(json.dumps(pred.tolist(), allow_nan=False), flush=True)
    finally:
        del image
        memory.close()


def _responses(stream, replies):
    try:
        for line in stream:
            replies.put(line)
    finally:
        replies.put(None)


class HybridSession:
    """ONNX-style session used by FastDetector. One request at a time per worker."""
    def __init__(self):
        import onnxruntime as ort
        source = ROOT/'models/picodet_layout_1x_table.onnx'
        if (MODELS/'source.sha256').read_text('ascii') != hashlib.sha256(source.read_bytes()).hexdigest():
            raise RuntimeError('Stale DirectML model')
        self.lock = threading.Lock()
        self.process = None
        self.local = None
        if 'DmlExecutionProvider' in ort.get_available_providers():
            try:
                self.local = _models()
            except Exception as exc:
                raise RuntimeError(f'DirectML initialization failed: {exc}') from exc
            return
        if sys.platform != 'win32' or not (RUNTIME/'onnxruntime').is_dir():
            raise RuntimeError('DirectML not installed')
        self.memory = SharedMemory(create=True, size=int(np.prod(SHAPE))*4)
        self.replies = queue.Queue()
        try:
            self.process = subprocess.Popen(
                [sys.executable, '-I', '-u', str(Path(__file__).resolve()), self.memory.name],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf8',
                creationflags=subprocess.CREATE_NO_WINDOW)
            self.reader = threading.Thread(target=_responses, args=(self.process.stdout,self.replies),
                                           daemon=True)
            self.reader.start()
        except Exception:
            self.close()
            raise

    def run(self, _, feeds):
        with self.lock:
            if self.local is not None:
                try:
                    return _validated(_infer(self.local, feeds['image'], feeds['scale_factor']))
                except Exception as exc:
                    raise RuntimeError(f'DirectML inference failed: {exc}') from exc
            if self.process.poll() is not None:
                raise RuntimeError('DirectML worker stopped')
            np.copyto(np.ndarray(SHAPE, dtype=np.float32, buffer=self.memory.buf), feeds['image'])
            self.process.stdin.write(json.dumps(feeds['scale_factor'].tolist())+'\n')
            self.process.stdin.flush()
            try:
                line = self.replies.get(timeout=15)
            except queue.Empty as exc:
                raise TimeoutError('DirectML inference timeout') from exc
            if not line:
                raise RuntimeError('DirectML worker exited')
            pred = np.asarray(json.loads(line), np.float32).reshape(-1,6)
            return _validated(pred)

    def close(self):
        if self.local is not None:
            self.local = None
            return
        if self.process is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            if hasattr(self,'reader') and self.reader.ident is not None:
                self.reader.join(timeout=1)
            self.process.stdout.close()
            self.process = None
        self.memory.close()
        self.memory.unlink()


if __name__ == '__main__':
    try:
        _worker(sys.argv[1])
    except Exception as exc:
        print('DirectML:', exc, file=sys.stderr)
        sys.exit(1)
