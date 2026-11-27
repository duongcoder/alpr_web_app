# -*- coding: utf-8 -*-
"""
03_train_and_export_onnx.py — Fine-tune PARSeq trên biển số Việt Nam + export ONNX.

- Load base PARSeq (torch.hub / strhub), fine-tune trên train_ready/labels.csv.
- Data augmentation: xoay ±22°, đổ bóng, lóa đèn phanh, downsample, motion blur.
- Export ONNX opset 14, input 1x3x32x128, permute vocab về đúng ITOS của C#.

Cách dùng:
  python 03_train_and_export_onnx.py ^
    --dataset "D:\\alpr_web_app\\ocr_training\\dataset" ^
    --output "D:\\alpr_web_app\\ocr_training\\parseq_vn_finetuned.onnx" ^
    --epochs 15 --batch-size 64 --lr 1e-4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from ocr_common import ITOS, imread_unicode, preprocess_direct

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Data augmentation (chuyên biệt bãi xe: xoay, bóng, lóa, downsample, motion blur)
# ---------------------------------------------------------------------------
def aug_rotate(img: np.ndarray, max_angle: float = 22.0) -> np.ndarray:
    h, w = img.shape[:2]
    angle = random.uniform(-max_angle, max_angle)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def aug_shadow(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    overlay = img.copy()
    pts = np.array([
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)],
    ], dtype=np.int32)
    cv2.fillPoly(overlay, [pts], (0, 0, 0))
    alpha = random.uniform(0.15, 0.45)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def aug_glare(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    overlay = img.copy()
    center = (random.randint(0, w), random.randint(0, h))
    axes = (random.randint(max(8, w // 10), max(12, w // 3)), random.randint(max(6, h // 4), max(10, h // 2)))
    cv2.ellipse(overlay, center, axes, random.randint(0, 180), 0, 360, (255, 255, 255), -1)
    alpha = random.uniform(0.10, 0.35)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def aug_downsample(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = random.uniform(0.35, 0.75)
    small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def aug_motion_blur(img: np.ndarray) -> np.ndarray:
    size = random.choice([3, 5, 7, 9])
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, :] = 1.0
    kernel = kernel / kernel.sum()
    return cv2.filter2D(img, -1, kernel)


def augment_image(img: np.ndarray) -> np.ndarray:
    if random.random() < 0.75:
        img = aug_rotate(img)
    if random.random() < 0.45:
        img = aug_shadow(img)
    if random.random() < 0.35:
        img = aug_glare(img)
    if random.random() < 0.35:
        img = aug_downsample(img)
    if random.random() < 0.30:
        img = aug_motion_blur(img)
    return img


class PlateDataset(Dataset):
    def __init__(self, rows: List[Dict], augment: bool = False):
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img = imread_unicode(row["image_path"])
        if img is None:
            img = np.zeros((32, 128, 3), dtype=np.uint8)
        if self.augment:
            img = augment_image(img)
        tensor = preprocess_direct(img)[0]  # (3,32,128)
        return torch.from_numpy(tensor), row["label"]


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    labels = [b[1] for b in batch]
    return imgs, labels


# ---------------------------------------------------------------------------
# Tokenizer helpers (tương thích nhiều phiên bản PARSeq)
# ---------------------------------------------------------------------------
def get_tokenizer(model):
    tok = getattr(model, "tokenizer", None)
    if tok is None:
        raise RuntimeError("Model không có tokenizer — không thể encode nhãn.")
    return tok


def get_itos(tok) -> List[str]:
    for attr in ("itos", "_itos", "vocab", "charset"):
        v = getattr(tok, attr, None)
        if v is not None and not isinstance(v, dict):
            return [str(x) for x in v]
    raise RuntimeError("Không lấy được ITOS từ tokenizer.")


def encode_label(tok, text: str) -> List[int]:
    """
    Encode 1 nhãn thành list token id (kết thúc bằng EOS).
    LƯU Ý: charset của PARSeq KHÔNG có dấu cách -> phải bỏ space trước khi encode.
    """
    text = (text or "").replace(" ", "")
    stoi = getattr(tok, "_stoi", None) or getattr(tok, "stoi", None)
    eos = int(getattr(tok, "eos_id", 0))
    if stoi is not None:
        # Non-autoregressive target: <chars...> + EOS (KHÔNG có BOS)
        return [int(stoi[c]) for c in text if c in stoi] + [eos]
    # fallback: dùng encode nhưng bỏ BOS nếu có
    if hasattr(tok, "encode"):
        ids = tok.encode(text)
        if isinstance(ids, torch.Tensor):
            ids = ids.flatten().tolist()
        if isinstance(ids, (list, tuple)) and len(ids) > 0 and isinstance(ids[0], (list, tuple)):
            ids = list(ids[0])
        bos = int(getattr(tok, "bos_id", -1))
        ids = [int(x) for x in ids]
        if ids and ids[0] == bos:
            ids = ids[1:]
        return ids
    raise RuntimeError("Không encode được nhãn.")


def build_perm(model_itos: List[str]) -> Optional[List[int]]:
    """
    Tạo bảng hoán vị để output ONNX theo đúng thứ tự ITOS của C#.
    Trả về None nếu model_itos đã trùng khớp ITOS.
    """
    n = len(model_itos)
    target = ITOS[:n]
    if target == model_itos:
        return None
    eos = model_itos.index("[E]") if "[E]" in model_itos else 0
    perm: List[int] = []
    for tok in target:
        perm.append(model_itos.index(tok) if tok in model_itos else eos)
    return perm


def load_model():
    """
    Load base PARSeq (pretrained) từ torch.hub.
    decode_ar=False: trả logits 1 lượt (không autoregressive) — đúng kiểu ONNX gốc
    và khớp greedy-argmax decode trong ParseqRecognizer.cs.
    """
    try:
        model = torch.hub.load("baudm/parseq", "parseq", pretrained=True, decode_ar=False)
        return model
    except TypeError:
        # phiên bản hubconf cũ không có decode_ar
        model = torch.hub.load("baudm/parseq", "parseq", pretrained=True)
        return model
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] torch.hub load thất bại: {e}")
        print("[WARN] Thử load từ package strhub...")
        from strhub.models.utils import load_from_checkpoint  # type: ignore
        model = load_from_checkpoint("baudm/parseq", map_location="cpu")
        return model


# ---------------------------------------------------------------------------
# LayerNorm primitive (để export ONNX opset 14 không cần LayerNormalization ≥17)
# ---------------------------------------------------------------------------
class PrimLayerNorm(nn.Module):
    """LayerNorm viết bằng phép primitive -> ONNX chỉ sinh ReduceMean/Sub/..."""

    def __init__(self, normalized_shape, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = float(eps)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
            self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        y = (x - mean) / torch.sqrt(var + self.eps)
        if self.weight is not None:
            y = y * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y


def replace_layernorm(module: nn.Module) -> int:
    """Đệ quy thay nn.LayerNorm bằng PrimLayerNorm (giữ weight/bias)."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.LayerNorm):
            new = PrimLayerNorm(
                child.normalized_shape,
                eps=child.eps,
                elementwise_affine=child.elementwise_affine,
            )
            if child.elementwise_affine:
                with torch.no_grad():
                    new.weight.copy_(child.weight)
                    new.bias.copy_(child.bias)
            setattr(module, name, new)
            count += 1
        else:
            count += replace_layernorm(child)
    return count


# ---------------------------------------------------------------------------
# CSV / split / evaluate / export
# ---------------------------------------------------------------------------
def read_rows(csv_path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("label") and r.get("image_path"):
                rows.append(r)
    return rows


def split_rows(rows: List[Dict], val_split: float) -> Tuple[List[Dict], List[Dict]]:
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * val_split))
    return rows[n_val:], rows[:n_val]


def decode_preds(logits: torch.Tensor, itos: List[str], eos_id: int) -> List[str]:
    preds = logits.argmax(dim=-1).detach().cpu().numpy()
    texts: List[str] = []
    for row in preds:
        chars: List[str] = []
        for idx in row:
            i = int(idx)
            if i == eos_id:
                break
            if 0 <= i < len(itos):
                tok = itos[i]
                if tok not in ("[B]", "[P]", "[E]"):
                    chars.append(tok)
        texts.append("".join(chars))
    return texts


def _fold_constant_where(onnx_path: str) -> int:
    """
    Thay các node Where có condition là HẰNG SỐ bằng nhánh tương ứng.
    Lý do: tracing sinh Where(bool,bool,bool) — ONNX Runtime không có kernel cho kiểu bool.
    Trả về số node đã fold.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(onnx_path)
    const_vals = {}
    for init in m.graph.initializer:
        const_vals[init.name] = numpy_helper.to_array(init)
    for node in m.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    const_vals[node.output[0]] = numpy_helper.to_array(attr.t)

    folded = 0
    new_nodes = []
    for node in m.graph.node:
        if node.op_type == "Where" and node.input[0] in const_vals:
            cond = const_vals[node.input[0]]
            if isinstance(cond, np.ndarray) and cond.dtype == np.bool_:
                if cond.all():
                    new_nodes.append(helper.make_node("Identity", [node.input[1]], [node.output[0]]))
                    folded += 1
                    continue
                if not cond.any():
                    new_nodes.append(helper.make_node("Identity", [node.input[2]], [node.output[0]]))
                    folded += 1
                    continue
        new_nodes.append(node)

    if folded:
        del m.graph.node[:]
        m.graph.node.extend(new_nodes)
        onnx.checker.check_model(m)
        onnx.save(m, onnx_path)
    return folded


def _fix_bool_where(onnx_path: str) -> int:
    """
    ONNX Runtime không có CPU kernel cho Where(bool, bool, bool).
    Chuyển X/Y bool -> uint8, Where, rồi Cast kết quả về bool.
    Trả về số node đã sửa.
    """
    import onnx
    from onnx import TensorProto, helper, shape_inference

    m = onnx.load(onnx_path)
    m2 = shape_inference.infer_shapes(m)
    types = {}
    for coll in (m2.graph.value_info, m2.graph.input, m2.graph.output):
        for v in coll:
            types[v.name] = v.type.tensor_type.elem_type
    for init in m2.graph.initializer:
        types[init.name] = init.data_type

    BOOL = TensorProto.BOOL
    fixed = 0
    new_nodes = []
    for n in m.graph.node:
        if n.op_type == "Where":
            xt = types.get(n.input[1])
            yt = types.get(n.input[2])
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
        onnx.save(m, onnx_path)
    return fixed


def _fold_trilu(onnx_path: str) -> int:
    """
    ONNX Runtime 1.18 (C#) chưa hỗ trợ Trilu. Nếu input Trilu là hằng số,
    tính sẵn np.triu/np.tril và thay bằng initializer.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    m = onnx.load(onnx_path)
    consts = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)

    folded = 0
    to_remove = []
    new_inits = []
    for n in m.graph.node:
        if n.op_type != "Trilu":
            continue
        x = consts.get(n.input[0])
        if x is None:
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
        onnx.save(m, onnx_path)
    return folded


def export_onnx(model: nn.Module, output: str, opset: int, perm: Optional[List[int]]) -> None:
    model.eval()

    class Wrapper(nn.Module):
        def __init__(self, m: nn.Module, p: Optional[List[int]]):
            super().__init__()
            self.m = m
            self.perm = None
            if p is not None:
                self.register_buffer("perm", torch.tensor(p, dtype=torch.long))

        def forward(self, x):
            out = self.m(x)
            if isinstance(out, tuple):
                out = out[0]
            if self.perm is not None:
                out = out.index_select(2, self.perm)
            return out

    # Export trên CPU để tránh lỗi device mismatch của torch.export/dynamo
    wrapper = Wrapper(model, perm).cpu().eval()

    # Thay LayerNorm bằng primitive để giữ đúng opset 14 (model gốc cũng opset 14)
    n_replaced = replace_layernorm(wrapper)
    print(f"[INFO] Đã thay {n_replaced} LayerNorm bằng primitive (opset {opset})")

    dummy = torch.randn(1, 3, 32, 128)
    export_kwargs = dict(
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        do_constant_folding=True,
    )
    # Legacy tracer (dynamo=False) để không fuse primitive thành LayerNormalization
    torch.onnx.export(wrapper, dummy, output, dynamo=False, **export_kwargs)
    print(f"[OK] Đã export ONNX: {output}")

    try:
        n_folded = _fold_constant_where(output)
        print(f"[INFO] Folded {n_folded} Where(bool) hằng số")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] Fold Where lỗi: {e}")

    try:
        n_fixed = _fix_bool_where(output)
        print(f"[INFO] Fixed {n_fixed} Where(bool) -> uint8")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] Fix Where(bool) lỗi: {e}")

    try:
        n_trilu = _fold_trilu(output)
        print(f"[INFO] Folded {n_trilu} Trilu -> constant")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] Fold Trilu lỗi: {e}")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = wrapper(dummy).numpy()
        got = sess.run(None, {"input": dummy.numpy()})[0]
        print(f"[OK] Verify ONNX: max abs diff = {np.abs(ref - got).max():.6f}")
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] Không verify được ONNX: {e}")


# ---------------------------------------------------------------------------
# Train + main
# ---------------------------------------------------------------------------
def train(args) -> int:
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"
    print(f"[INFO] Device: {device}")

    csv_path = os.path.join(args.dataset, "labels.csv")
    if not os.path.isfile(csv_path):
        print(f"[LỖI] Không thấy {csv_path}")
        return 1
    rows = read_rows(csv_path)
    if args.limit > 0:
        rows = rows[: args.limit]
    if len(rows) < 2:
        print(f"[LỖI] Cần ít nhất 2 mẫu, hiện có {len(rows)}")
        return 1

    train_rows, val_rows = split_rows(rows, args.val_split)
    print(f"[INFO] Train: {len(train_rows)} | Val: {len(val_rows)}")

    ds_train = PlateDataset(train_rows, augment=True)
    ds_val = PlateDataset(val_rows, augment=False)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, collate_fn=collate_fn, pin_memory=(device != "cpu"))
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_fn)

    model = load_model().to(device)

    if getattr(args, "freeze_encoder", False):
        for p in model.model.encoder.parameters():
            p.requires_grad = False
        print("[INFO] Đã đóng băng encoder — chỉ fine-tune decoder/head")

    tok = get_tokenizer(model)
    itos = get_itos(tok)
    eos_id = int(getattr(tok, "eos_id", 0))
    perm = build_perm(itos)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Model ITOS: {len(itos)} | Perm: {'identity' if perm is None else 'custom'} | "
          f"trainable={n_trainable/1e6:.1f}M")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    out_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best_checkpoint.pt")
    best_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        t0 = time.time()
        for imgs, labels in dl_train:
            imgs = imgs.to(device)
            logits = model(imgs)
            if isinstance(logits, tuple):
                logits = logits[0]
            L = logits.shape[1]
            B = logits.shape[0]
            tgt = torch.full((B, L), -100, dtype=torch.long, device=device)
            for i, lab in enumerate(labels):
                ids = encode_label(tok, lab)[:L]
                if ids:
                    tgt[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            loss = criterion(logits.permute(0, 2, 1), tgt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in dl_val:
                logits = model(imgs.to(device))
                if isinstance(logits, tuple):
                    logits = logits[0]
                preds = decode_preds(logits, itos, eos_id)
                for p, l in zip(preds, labels):
                    total += 1
                    # So sánh sau khi bỏ dấu cách (charset PARSeq không có space)
                    if p.replace(" ", "").upper() == l.replace(" ", "").upper():
                        correct += 1
        acc = correct / max(total, 1)
        avg_loss = total_loss / max(n_batches, 1)
        print(f"[Epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} | val_acc={acc:.4f} | {time.time()-t0:.1f}s")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), best_path)
            print(f"  -> Lưu checkpoint tốt nhất (acc={acc:.4f})")

    if os.path.isfile(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        print(f"[INFO] Đã nạp checkpoint tốt nhất (acc={best_acc:.4f})")

    export_onnx(model, args.output, args.opset, perm)
    with open(os.path.join(out_dir, "itos.json"), "w", encoding="utf-8") as f:
        json.dump({"itos": ITOS, "model_itos": itos, "perm": perm}, f, ensure_ascii=False, indent=2)
    print("[DONE] Hoàn tất fine-tune + export ONNX.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fine-tune PARSeq + export ONNX cho biển VN")
    ap.add_argument("--dataset", default="./dataset", help="Thư mục dataset (chứa labels.csv)")
    ap.add_argument("--output", default="./parseq_vn_finetuned.onnx", help="Đường dẫn ONNX đầu ra")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="Đóng băng encoder ViT, chỉ fine-tune decoder (giữ đặc trưng gốc)")
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0, help="Giới hạn số mẫu (0 = tất cả)")
    args = ap.parse_args()
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
