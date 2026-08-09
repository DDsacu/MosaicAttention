"""Compare pooled global-attention maps for candidate pooling block sizes."""
from __future__ import annotations
import argparse, gzip, json, math
from pathlib import Path
import torch
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from sparse_vggt.selector import predict_block_probabilities

def first_sequence(root: Path, category: str, n: int) -> list[str]:
    with gzip.open(root / category / "frame_annotations.jgz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    groups = {}
    rows = data.values() if isinstance(data, dict) else data
    for row in rows:
        key = row.get("sequence_name")
        if key is not None:
            groups.setdefault(key, []).append(row)
    for frames in groups.values():
        paths = [root / row["image"]["path"] for row in frames if (root / row["image"]["path"]).is_file()]
        if len(paths) >= n:
            return [str(p) for p in paths[:n]]
    raise RuntimeError(f"No sequence with {n} local frames found in {category}")

def stats(prob: torch.Tensor) -> dict:
    p = prob.float().clamp_min(1e-12); p = p / p.sum(dim=-1, keepdim=True)
    n = p.shape[-1]; topk = max(1, math.ceil(.1*n))
    entropy = (-(p*p.log()).sum(dim=-1) / max(math.log(n), 1.0)).mean()
    sorted_p = p.sort(dim=-1).values; idx = torch.arange(1,n+1,device=p.device,dtype=p.dtype)
    gini = (2*(sorted_p*idx).sum(dim=-1)/n-(n+1)/n).mean()
    return {"topk_mass": float(p.topk(topk,dim=-1).values.sum(dim=-1).mean()), "normalized_entropy": float(entropy), "gini": float(gini), "q_blocks": int(p.shape[-2]), "k_blocks": int(p.shape[-1])}

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=Path("/home/pzz/data/CO3Dv2_fewview")); ap.add_argument("--category",default="apple"); ap.add_argument("--num-frames",type=int,default=10); ap.add_argument("--block-sizes",default="32,64,96,128,192,256"); ap.add_argument("--output",type=Path,default=Path("evaluation/outputs/co3d_global_map_sweep.json")); a=ap.parse_args()
    from vggt.utils.load_fn import load_and_preprocess_images
    images=load_and_preprocess_images(first_sequence(a.root,a.category,a.num_frames)); runner=VGGTInferenceRunner(RunnerConfig(attention="dense",dtype="float16")); captured={}; blocks=runner.model.aggregator.global_blocks
    for lid,block in enumerate(blocks):
        def observe(q,k,scale,lid=lid): captured[lid]=(q.detach(),k.detach())
        block.attn.attention_observer=observe
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.float16): runner.model(images.to(runner.device))
    if len(captured)!=len(blocks): raise RuntimeError(f"Captured {len(captured)}/{len(blocks)} global layers")
    sizes=[int(x.strip()) for x in a.block_sizes.split(",") if x.strip()]; result={"protocol":"dense VGGT global Q/K pooled selector-map sweep","category":a.category,"num_frames":a.num_frames,"block_sizes":sizes,"layers":{}}
    for lid,(q,k) in captured.items(): result["layers"][str(lid)]={str(s):stats(predict_block_probabilities(q,k,q_block_size=s,k_block_size=s).cpu()) for s in sizes}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2),encoding="utf-8"); print(f"Saved: {a.output}")
if __name__ == "__main__": main()
