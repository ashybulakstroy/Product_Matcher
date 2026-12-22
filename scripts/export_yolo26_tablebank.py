"""Export the TableBank checkpoint used in benchmark_new_routes and check raw outputs."""
from benchmark_new_routes import T,ROOT,Yolo,np,sys
sys.path.insert(0,str(T/'ov38libs'))
import torch,onnx,onnxruntime as ort
torch.set_num_threads(4)
net=Yolo().net
size=int(sys.argv[1]) if len(sys.argv)>1 else 640
x=torch.rand(1,3,size,size)
with torch.no_grad():
 ref=net(x)[0].numpy()
head=net.model[-1]
head.export=True
head.format='onnx'
path=ROOT/'models'/('yolo26n-tablebank.onnx' if size==640 else f'yolo26n-tablebank-{size}.onnx')
torch.onnx.export(net,x,str(path),opset_version=17,dynamo=False,input_names=['image'],output_names=['boxes'])
onnx.checker.check_model(str(path))
actual=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).run(None,{'image':x.numpy()})[0]
print(path,actual.shape,np.max(abs(actual-ref)))
np.testing.assert_allclose(actual,ref,atol=.01,rtol=.0001)
