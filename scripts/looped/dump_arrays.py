import numpy as np, sys
p=sys.argv[1] if len(sys.argv)>1 else '/home/grego/LLM/looped_runs/sensenova_bf16/smoke/ar_r0/softloop.npz'
z=np.load(p)
np.set_printoptions(precision=6, suppress=True, linewidth=200)
for k in ['dh_read','dh_pass','flips','m_rows','ent_rows','top1_rows','fed_ids','hn_read','hn_pass']:
    if k in z.files:
        print(k, z[k].shape)
        print(z[k][..., :6])
