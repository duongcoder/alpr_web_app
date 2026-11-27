# -*- coding: utf-8 -*-
"""
05_patch_onnx_compat.py — Patch ONNX để tương thích ONNX Runtime 1.18 (C#).

- Fold Trilu có input hằng số -> initializer (ORT 1.18 không có kernel Trilu).
- Fix Where(bool,bool,bool) -> Cast(uint8) ... Cast(bool) (ORT 1.18 thiếu kernel bool).

Cách dùng:
  python 05_patch_onnx_compat.py --onnx parseq_vn_finetuned.onnx
"""

from __future__ import annotations

import argparse
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


def fold_trilu(path: str) -> int:
    m = onnx.load(path)
    consts = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    folded, to_remove, new_inits = 0, [], []
    for n in m.graph.node:
        if n.op_type != "Trilu":
            continue
        x = consts.get(n.input[0])
        if x is None:
            print(f"[WARN] Trilu {n.name}: input không phải hằng số, bỏ qua")
            continue
        k_arr = consts.get(n.input[1]) if len(n.input) > 1 else None
        k = int(np.asarray(k_arr).reshape(-1)[0]) if k_arr is not None else 0
        upper = 1
        for a in n.attribute:
            if a.name == "upper":
                upper = int(a.i)
        y = np.triu(x, k=k) if upper else np.tril(x, k=k)
        new_inits.append(numpy_helper.from_array(y.astype(x.dtype), n.output[0]))
        to_remove.append(n)
        folded += 1
    if folded:
        for n in to_remove:
            m.graph.node.remove(n)
        m.graph.initializer.extend(new_inits)
        onnx.checker.check_model(m)
        onnx.save(m, path)
    return folded


def fix_bool_where(path: str) -> int:
    m = onnx.load(path)
    m2 = shape_inference.infer_shapes(m)
    types = {}
    for coll in (m2.graph.value_info, m2.graph.input, m2.graph.output):
        for v in coll:
            types[v.name] = v.type.tensor_type.elem_type
    for init in m2.graph.initializer:
        types[init.name] = init.data_type
    BOOL = TensorProto.BOOL
    fixed, new_nodes = 0, []
    for n in m.graph.node:
        if n.op_type == "Where":
            xt, yt = types.get(n.input[1]), types.get(n.input[2])
            if xt == BOOL or yt == BOOL:
                target = TensorProto.UINT8
                if xt not in (None, BOOL):
                    target = xt
                elif yt not in (None, BOOL):
                    target = yt
                x_in, y_in = n.input[1], n.input[2]
                p = (n.name or "where") + "_fix_"
                if xt == BOOL:
                    new_nodes.append(helper.make_node("Cast", [x_in], [p + "x"], to=target))
                    x_in = p + "x"
                if yt == BOOL:
                    new_nodes.append(helper.make_node("Cast", [y_in], [p + "y"], to=target))
                    y_in = p + "y"
                new_nodes.append(helper.make_node("Where", [n.input[0], x_in, y_in], [p + "out"]))
                new_nodes.append(helper.make_node("Cast", [p + "out"], [n.output[0]], to=BOOL))
                fixed += 1
                continue
        new_nodes.append(n)
    if fixed:
        del m.graph.node[:]
        m.graph.node.extend(new_nodes)
        onnx.checker.check_model(m)
        onnx.save(m, path)
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch ONNX tương thích ORT 1.18")
    ap.add_argument("--onnx", required=True)
    args = ap.parse_args()

    print(f"[INFO] Patch {args.onnx}")
    n1 = fold_trilu(args.onnx)
    print(f"[OK] Folded {n1} Trilu")
    n2 = fix_bool_where(args.onnx)
    print(f"[OK] Fixed {n2} Where(bool)")

    import onnxruntime as ort

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: np.zeros((1, 3, 32, 128), np.float32)})[0]
    print(f"[OK] ORT load + inference: input={name} out={out.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
