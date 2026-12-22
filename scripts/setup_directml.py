"""Install the isolated DirectML runtime and split the verified PicoDet model."""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'models/picodet_layout_1x_table.onnx'
RUNTIME = ROOT / '.venv/grid-directml'
TARGET = ROOT / 'models/directml'


def install(folder, *packages):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:',
                    '--no-deps', '--target', str(folder), *packages], check=True)


def main():
    if sys.platform != 'win32':
        raise SystemExit('DirectML requires Windows')
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != 'e62882aa0eedd7aa417e7a1ef0042f1a106a2492f32c2fed492e9b3145c2d1ba':
        raise SystemExit('Unexpected PicoDet weights; verify split points before conversion')
    if not (RUNTIME/'onnxruntime_directml-1.24.4.dist-info').is_dir():
        install(RUNTIME, 'onnxruntime-directml==1.24.4')
    if len(sys.argv)==3 and sys.argv[1]=='--convert':
        sys.path.insert(0,sys.argv[2])
        import onnx
        graph = onnx.load(SOURCE).graph
        heads = [n.input[0] for n in graph.node if n.op_type=='Split'][:4]
        TARGET.mkdir(exist_ok=True)
        onnx.utils.extract_model(str(SOURCE), str(TARGET/'features.onnx'), ['image'], heads)
        onnx.utils.extract_model(str(SOURCE), str(TARGET/'boxes.onnx'), heads+['scale_factor'],
                                 [v.name for v in graph.output])
        (TARGET/'source.sha256').write_text(digest,encoding='ascii')
        return
    # Windows locks imported .pyd files until the interpreter exits.
    with tempfile.TemporaryDirectory() as tmp:
        install(tmp, 'onnx==1.23.2', 'ml_dtypes==0.7.0', 'protobuf==7.37.0')
        subprocess.run([sys.executable, __file__, '--convert', tmp], check=True)
    print('DirectML ready:',TARGET)


if __name__=='__main__':
    main()
