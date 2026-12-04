import numpy as np, json, struct
def quant(W):
    """int8 per-column quantization; returns bytes + scales"""
    s = np.abs(W).max(0) / 127.0; s[s == 0] = 1.0
    Q = np.clip(np.round(W / s), -127, 127).astype(np.int8)
    return Q, s.astype(np.float32)
def save_mlp(path, m, meta):
    W1, s1 = quant(m.coefs_[0])
    np.savez_compressed(path + '.npz', W1=W1, s1=s1, b1=m.intercepts_[0].astype(np.float32), W2=m.coefs_[1].astype(np.float32), b2=m.intercepts_[1].astype(np.float32))
    # raw little-endian binary for the pure-Python runtime
    with open(path + '.bin', 'wb') as f:
        f.write(W1.tobytes(order='C'))
    meta = dict(meta, n_in=int(W1.shape[0]), n_hidden=int(W1.shape[1]), s1=s1.tolist(), b1=m.intercepts_[0].tolist(),
                W2=m.coefs_[1].tolist(), b2=m.intercepts_[1].tolist())
    json.dump(meta, open(path + '.json', 'w'))
def mlp_forward_q(X, path):
    z = np.load(path + '.npz'); W1 = z['W1'].astype(np.float32) * z['s1']
    h = np.maximum(X @ W1 + z['b1'], 0); return h @ z['W2'] + z['b2']
