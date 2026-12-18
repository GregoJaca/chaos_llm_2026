import torch
torch.manual_seed(0)
dev='cuda'
def chk(name, f, *args):
    out=f(*args)
    d=(out-out[0:1]).abs().reshape(out.shape[0],-1).max(1).values
    nd=(out-out[0:1]).float().reshape(out.shape[0],-1).norm(dim=1)
    print(name, tuple(out.shape), 'maxdiff', d.tolist(), 'normdiff', nd.tolist())

Wbf=torch.randn(2304,2304,device=dev,dtype=torch.bfloat16)
Wf=torch.randn(2304,2304,device=dev,dtype=torch.float32)
for B in [3,4,5,8]:
    X=torch.randn(B,4,2304,device=dev,dtype=torch.bfloat16); X=X[0:1].expand(B,-1,-1).contiguous()
    chk(f'mm_bf16 B={B}', lambda x: x@Wbf, X)
    chk(f'lin_bf16 B={B}', lambda x: torch.nn.functional.linear(x,Wbf), X)
    Xf=X.float()
    chk(f'mm_f32 B={B}', lambda x: x@Wf, Xf)
    chk(f'lin_f32 B={B}', lambda x: torch.nn.functional.linear(x,Wf), Xf)
    # also M=61 flattened
    Y=torch.randn(B,61,2304,device=dev,dtype=torch.bfloat16); Y=Y[0:1].expand(B,-1,-1).contiguous()
    chk(f'mm_bf16_61 B={B}', lambda x: x@Wbf, Y)
    # matmul with tf32 on/off? 
torch.backends.cuda.matmul.allow_tf32 = False
for B in [3,4,5]:
    Xf=torch.randn(B,61,2304,device=dev,dtype=torch.float32); Xf=Xf[0:1].expand(B,-1,-1).contiguous()
    chk(f'mm_f32_61tf32off B={B}', lambda x: x@Wf, Xf)

for B in [3,4,5]:
    x=torch.randn(B,4096,61,device=dev,dtype=torch.bfloat16); x=x[0:1].expand(B,-1,-1).contiguous()
    w=torch.randn(4096,1,4,device=dev,dtype=torch.bfloat16)
    # need seq 61 -> conv kernel 4 gives 58 if no pad; model pads left 3
    xp=torch.nn.functional.pad(x,(3,0))
    chk(f'conv1d B={B}', lambda x: torch.nn.functional.conv1d(x,w,groups=4096), xp)
for B in [3,4,5]:
    Wq=torch.randn(4096,4096,device=dev,dtype=torch.bfloat16)
    X=torch.randn(B,61,4096,device=dev,dtype=torch.bfloat16); X=X[0:1].expand(B,-1,-1).contiguous()
    chk(f'lin_big_bf16 B={B}', lambda x: torch.nn.functional.linear(x,Wq), X)
    Xf=X.float(); Wqf=Wq.float()
    chk(f'lin_big_f32 B={B}', lambda x: torch.nn.functional.linear(x,Wqf), Xf)

for B in [3,4,5]:
    q=torch.randn(B,32,61,128,device=dev,dtype=torch.bfloat16); q=q[0:1].expand(B,-1,-1,-1).contiguous()
    k=torch.randn(B,8,61,128,device=dev,dtype=torch.bfloat16); k=k[0:1].expand(B,-1,-1,-1).contiguous()
    v=torch.randn(B,8,61,128,device=dev,dtype=torch.bfloat16); v=v[0:1].expand(B,-1,-1,-1).contiguous()
    k=k.repeat_interleave(4,1); v=v.repeat_interleave(4,1)
    chk(f'sdpa B={B}', lambda q,k,v: torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True), q,k,v)
