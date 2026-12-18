import sys, json, numpy as np
p = sys.argv[1]
if not p.endswith('.npz'):
    p = p.rstrip('/') + '/softloop.npz'
z = np.load(p, allow_pickle=True)
print("keys", z.files)
for k in ['R','r','dirs','steps','layers','prompt_ids']:
    if k in z.files:
        v=z[k]
        print(k, v.shape, v if v.size<30 else v[:10])
for k in ['dh_read','dh_pass','hn_read','hn_pass','flips','m_rows','m_ref','ent_ref','exit_exp_rows','dh_lp','hn_lp']:
    if k in z.files:
        a=z[k]
        if a.size==0:
            print(k, 'EMPTY', a.shape); continue
        print(k, a.shape, a.dtype, 'min', float(np.nanmin(a)), 'max', float(np.nanmax(a)),
              'mean', float(np.nanmean(a)))
        if k in ('dh_read','flips','m_rows','m_ref','ent_ref'):
            print('  t0..4', np.round(np.asarray(a[..., :5], dtype=float), 5).tolist())
if 'h_ref_read' in z.files:
    print('h_ref_read', z['h_ref_read'].shape, 'norm0', float(np.linalg.norm(z['h_ref_read'][0])))
    print('h_ref_pass', z['h_ref_pass'].shape, 'h_ref_layers', z['h_ref_layers'].shape)
if 'meta_json' in z.files:
    print('meta', z['meta_json'])
