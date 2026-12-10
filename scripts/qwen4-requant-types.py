#!/usr/bin/env python3
# Write a llama-quantize --tensor-type-file for Qwen4-35B-A3B UD-Q4_K_XL.
# Every quantizable tensor keeps its current type (llama-quantize copies it unchanged),
# except the large non-expert Q8_0 matrices listed in POLICY, which become k-quants.
# Usage: qwen4-requant-types.py <llama.cpp>/gguf-py <first gguf shard> > types.txt
import sys, re
sys.path.insert(0, sys.argv[1])
import gguf

# attention q / qkv_gate / output and ssm_out -> Q5_K; hyper-connection matrices -> Q6_K.
# Shared experts, attn_k/v and beta/alpha stay Q8_0 (fused kernels expect Q8_0 there).
POLICY = [
    (r'\.attn_qkv_gate\.weight$', 'q5_k'),
    (r'\.attn_q\.weight$',        'q5_k'),
    (r'\.attn_output\.weight$',   'q5_k'),
    (r'\.ssm_out\.weight$',       'q5_k'),
    (r'hc_(attn|ffn)_(up|down_inject)\.weight$', 'q6_k'),
    (r'^output_hc_(up|down)\.weight$',           'q6_k'),
]

path = sys.argv[2]
paths = [path]
m = re.match(r'(.*-)00001-of-(\d{5})\.gguf$', path)
if m:
    paths = ['%s%05d-of-%s.gguf' % (m.group(1), i, m.group(2)) for i in range(1, int(m.group(2)) + 1)]
changed = 0
for p in paths:
    for t in gguf.GGUFReader(p).tensors:
        if len(t.shape) < 2 or not t.name.endswith('weight'):
            continue
        cur = t.tensor_type.name.lower()
        new = cur
        if t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            for pat, typ in POLICY:
                if re.search(pat, t.name):
                    new = typ
                    break
        changed += new != cur
        print('^%s$=%s' % (re.escape(t.name), new))
print('changed %d tensors' % changed, file=sys.stderr)
