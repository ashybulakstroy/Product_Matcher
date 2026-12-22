"""Export fitted receipt boundaries to ONNX. -1 excludes WhatsApp, 0..2 are validation folds."""

from benchmark_outer import ROOT, T, path, nn, torch, features, sys, np

sys.path.insert(0, str(T / "ov38libs"))
import onnx, onnxruntime as ort


class Bounds(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.net = nn.Sequential(
            features(),
            nn.Sequential(
                nn.Conv2d(96, 12, 1),
                nn.BatchNorm2d(12),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(12 * 14 * 10, 256),
            ),
        )
        self.net.load_state_dict(torch.load(path(g), weights_only=True))
        self.register_buffer("bins", (torch.arange(64) + 0.5) / 64)

    def forward(self, x):
        return (self.net(x).reshape(4, 64).softmax(-1) * self.bins).sum(-1)


if __name__ == "__main__":
    for g in (-1, 0, 1, 2):
        output = (
            ROOT / "models/fastest_grid.onnx" if g == -1 else T / f"grid_fold_{g}.onnx"
        )
        net = Bounds(g).eval()
        x = torch.rand(1, 3, 224, 160)
        torch.onnx.export(
            net,
            x,
            str(output),
            opset_version=17,
            dynamo=False,
            input_names=["image"],
            output_names=["bounds"],
        )
        onnx.checker.check_model(str(output))
        session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
        np.testing.assert_allclose(
            session.run(None, {"image": x.numpy()})[0],
            net(x).detach().numpy(),
            atol=1e-5,
        )
        print(output)
