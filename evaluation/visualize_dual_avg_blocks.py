"""Build an interactive Dual-vs-Avg block-selection explorer for one visual sample."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from evaluation.common import write_json_atomic
from evaluation.run_visual_collapse_suite import write_viewer
from evaluation.run_visual_inference import (
    forward_once,
    load_model,
    resolve_dtype,
)


def block_patch_statistics(
    images: np.ndarray, *, patch_size: int, block_size: int
) -> dict[str, list[float]]:
    """Return per-key-block texture variation and edge energy."""
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("Expected images with shape (frames, height, width, 3)")
    frames, height, width, _ = images.shape
    grid_height, grid_width = height // patch_size, width // patch_size
    cropped = images[:, : grid_height * patch_size, : grid_width * patch_size]
    gray = cropped.mean(axis=-1)
    gradient_y, gradient_x = np.gradient(gray, axis=(1, 2))
    gradient = np.sqrt(gradient_x**2 + gradient_y**2)
    patch_texture: list[float] = []
    patch_edge: list[float] = []
    for frame in range(frames):
        for row in range(grid_height):
            for column in range(grid_width):
                ys = slice(row * patch_size, (row + 1) * patch_size)
                xs = slice(column * patch_size, (column + 1) * patch_size)
                patch_texture.append(float(gray[frame, ys, xs].std()))
                patch_edge.append(float(gradient[frame, ys, xs].mean()))
    result = {"texture_std": [], "edge_energy": []}
    for start in range(0, len(patch_texture), block_size):
        end = min(start + block_size, len(patch_texture))
        result["texture_std"].append(float(np.mean(patch_texture[start:end])))
        result["edge_energy"].append(float(np.mean(patch_edge[start:end])))
    return result


def categorize_row(
    average: np.ndarray, dual: np.ndarray, mass: np.ndarray
) -> dict[str, list[list[float | int]]]:
    if average.shape != dual.shape or average.shape != mass.shape:
        raise ValueError("Mask and mass rows must have identical shapes")
    categories = {
        "dual_only": dual & ~average,
        "avg_only": average & ~dual,
        "common": average & dual,
    }
    return {
        name: [[int(index), round(float(mass[index]), 8)] for index in np.flatnonzero(mask)]
        for name, mask in categories.items()
    }


def capture_dense_qk(model: Any, images: Any, layer_ids: list[int], device: str, dtype: Any):
    captured: dict[int, dict[str, Any]] = {}
    blocks = model.aggregator.global_blocks
    for layer_id in layer_ids:
        def observe(*, q, k, scale, selected_layer=layer_id):
            captured[selected_layer] = {
                "q": q.detach().cpu(),
                "k": k.detach().cpu(),
                "scale": float(scale),
            }

        blocks[layer_id].attn.attention_observer = observe
    prediction = forward_once(model, images, device=device, dtype=dtype)
    del prediction
    for layer_id in layer_ids:
        blocks[layer_id].attn.attention_observer = None
    missing = sorted(set(layer_ids) - set(captured))
    if missing:
        raise RuntimeError(f"Dense Q/K capture missed global layers: {missing}")
    return captured


def exact_dense_block_mass(
    captured: dict[str, Any],
    *,
    frames: int,
    tokens_per_frame: int,
    special_tokens: int,
    q_block_size: int,
    k_block_size: int,
    device: str,
) -> np.ndarray:
    """Compute exact Dense patch attention mass without materializing full attention."""
    import torch

    from sparse_vggt.tokens import get_patch_tokens, get_special_tokens

    q = captured["q"].to(device)
    k = captured["k"].to(device)
    patch_q = get_patch_tokens(q, frames, tokens_per_frame, special_tokens)
    patch_k = get_patch_tokens(k, frames, tokens_per_frame, special_tokens)
    special_k = get_special_tokens(k, frames, tokens_per_frame, special_tokens)
    complete_k = patch_k if special_k is None else torch.cat((patch_k, special_k), dim=-2)
    patch_tokens = patch_k.shape[-2]
    query_blocks = math.ceil(patch_q.shape[-2] / q_block_size)
    key_blocks = math.ceil(patch_tokens / k_block_size)
    output = torch.empty(
        (patch_q.shape[1], query_blocks, key_blocks), dtype=torch.float32
    )
    key_transposed = complete_k.transpose(-1, -2)
    for query_block in range(query_blocks):
        start = query_block * q_block_size
        end = min(start + q_block_size, patch_q.shape[-2])
        logits = torch.matmul(patch_q[:, :, start:end].float(), key_transposed.float())
        probabilities = torch.softmax(logits * captured["scale"], dim=-1)[..., :patch_tokens]
        if patch_tokens % k_block_size:
            probabilities = torch.nn.functional.pad(
                probabilities, (0, k_block_size - patch_tokens % k_block_size)
            )
        mass = probabilities.reshape(
            probabilities.shape[0], probabilities.shape[1], probabilities.shape[2],
            key_blocks, k_block_size,
        ).sum(dim=-1).mean(dim=-2)
        output[:, query_block] = mass[0].cpu()
        del logits, probabilities, mass
    del q, k, patch_q, patch_k, complete_k, key_transposed
    torch.cuda.empty_cache()
    return output.numpy()


def capture_sparse_masks(
    model: Any,
    images: Any,
    *,
    ratio: float,
    pool_mode: str,
    layer_ids: list[int],
    selectable_key_blocks: int,
    device: str,
    dtype: Any,
) -> tuple[dict[int, np.ndarray], float]:
    import torch

    from sparse_vggt import (
        SparseAttentionConfig,
        disable_sparse_global_attention,
        enable_sparse_global_attention,
    )

    disable_sparse_global_attention(model)
    runtime = enable_sparse_global_attention(
        model,
        SparseAttentionConfig(
            sparse_ratio=ratio,
            pool_mode=pool_mode,
            task_policy="none",
            selection_scope="row",
            token_layout="frame_major_1d",
            backend="fp16_sparse",
            mask_mode="capture",
            keep_special_blocks=True,
        ),
    )
    prediction = forward_once(model, images, device=device, dtype=dtype)
    del prediction
    masks = {
        layer_id: runtime.block_masks[layer_id][0, ..., :selectable_key_blocks]
        .detach().cpu().numpy().astype(bool)
        for layer_id in layer_ids
    }
    actual = runtime.actual_global_sparsity()
    disable_sparse_global_attention(model)
    torch.cuda.empty_cache()
    if actual is None:
        raise RuntimeError("Sparse runtime did not record a mask")
    return masks, actual


def write_processed_frames(images: Any, output_dir: Path) -> tuple[list[str], np.ndarray]:
    array = images.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    array = np.clip(array, 0.0, 1.0)
    frame_dir = output_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for index, frame in enumerate(array):
        name = f"frames/{index:02d}.png"
        Image.fromarray(np.round(frame * 255).astype(np.uint8)).save(output_dir / name)
        names.append(name)
    return names, array


def build_payload(
    *,
    sample: dict[str, Any],
    frame_names: list[str],
    image_array: np.ndarray,
    ratios: list[float],
    layer_ids: list[int],
    masses: dict[int, np.ndarray],
    masks: dict[str, dict[str, dict[int, np.ndarray]]],
    actual_sparsity: dict[str, dict[str, float]],
    patch_size: int,
    q_block_size: int,
    k_block_size: int,
) -> dict[str, Any]:
    frames, height, width, _ = image_array.shape
    grid_height, grid_width = height // patch_size, width // patch_size
    patch_tokens = frames * grid_height * grid_width
    # The physical block containing the first special token is forced by the
    # runtime even when its prefix still contains tail patch tokens.  Exclude
    # that mixed boundary block and every later forced block from attribution.
    key_blocks = patch_tokens // k_block_size
    block_stats = block_patch_statistics(
        image_array, patch_size=patch_size, block_size=k_block_size
    )
    ratio_payload: dict[str, Any] = {}
    recommendation = None
    recommendation_count = -1
    for ratio in ratios:
        ratio_key = f"s{round(100 * ratio)}"
        layers: dict[str, Any] = {}
        for layer_id in layer_ids:
            average = masks[ratio_key]["avg"][layer_id]
            dual = masks[ratio_key]["dual"][layer_id]
            if average.shape != dual.shape or average.shape[-1] != key_blocks:
                raise ValueError("Captured mask shape does not match token geometry")
            heads = []
            for head in range(average.shape[0]):
                rows = []
                for query_block in range(average.shape[1]):
                    row = categorize_row(
                        average[head, query_block],
                        dual[head, query_block],
                        masses[layer_id][head, query_block, :key_blocks],
                    )
                    difference_count = len(row["dual_only"]) + len(row["avg_only"])
                    if ratio_key == "s80" and difference_count > recommendation_count:
                        recommendation_count = difference_count
                        recommendation = {
                            "ratio": ratio_key,
                            "layer": layer_id,
                            "head": head,
                            "query_block": query_block,
                        }
                    rows.append(row)
                heads.append({"rows": rows})
            layers[str(layer_id)] = {
                "heads": heads,
                "query_blocks": average.shape[1],
                "key_blocks": average.shape[2],
            }
        ratio_payload[ratio_key] = {
            "requested_sparsity": ratio,
            "actual_sparsity": actual_sparsity[ratio_key],
            "layers": layers,
        }
    return {
        "title": f"Dual vs Avg block explorer — {sample['title']}",
        "sample": {"id": sample["id"], "title": sample["title"]},
        "frames": frame_names,
        "geometry": {
            "frames": frames,
            "height": height,
            "width": width,
            "patch_size": patch_size,
            "grid_height": grid_height,
            "grid_width": grid_width,
            "patches_per_frame": grid_height * grid_width,
            "q_block_size": q_block_size,
            "k_block_size": k_block_size,
        },
        "ratios": ratio_payload,
        "layer_ids": layer_ids,
        "block_stats": block_stats,
        "recommended": recommendation,
        "definitions": {
            "dual_only": "Selected by Dual but not Avg; under fixed-budget legacy scoring these are promoted Max-side disagreements.",
            "avg_only": "Selected by Avg but evicted by Dual at the same row-wise budget.",
            "common": "Selected by both Avg and Dual.",
            "mass": "Exact Dense attention probability mass from the query block to the patch key block, averaged over query tokens.",
        },
    }


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "Dual-vs-Avg block explorer",
        f"sample: {payload['sample']['id']}",
        f"layers: {','.join(map(str, payload['layer_ids']))}",
        "ratio\tlayer\tdual_only\tavg_only\tcommon\toverlap_jaccard",
    ]
    for ratio_key, ratio in payload["ratios"].items():
        for layer_id, layer in ratio["layers"].items():
            dual_only = avg_only = common = 0
            for head in layer["heads"]:
                for row in head["rows"]:
                    dual_only += len(row["dual_only"])
                    avg_only += len(row["avg_only"])
                    common += len(row["common"])
            union = common + dual_only + avg_only
            lines.append(
                f"{ratio_key}\t{layer_id}\t{dual_only}\t{avg_only}\t{common}\t"
                f"{common / union if union else 1.0:.6f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_explorer(path: Path, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    layer_options = "".join(f'<option value="{layer}">Layer {layer}</option>' for layer in payload["layer_ids"])
    path.write_text(
        f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(payload['title'])}</title>
<style>
:root {{ color-scheme:dark; font-family:Inter,system-ui,sans-serif; }}
body {{ margin:0; padding:20px; background:#09101e; color:#edf2ff; }}
h1,h2 {{ margin:0 0 10px; }} p {{ color:#bac6df; }}
.controls {{ display:flex; flex-wrap:wrap; gap:12px; margin:14px 0; }}
select,input,button {{ font:inherit; color:#edf2ff; background:#151e33; border:1px solid #52617f; border-radius:7px; padding:7px 10px; }}
.panel {{ background:#121b2e; border:1px solid #2e3b5d; border-radius:12px; padding:13px; margin:14px 0; overflow:auto; }}
.split {{ display:grid; grid-template-columns:minmax(500px,1.1fr) minmax(420px,.9fr); gap:14px; }}
canvas {{ display:block; max-width:100%; border-radius:7px; background:#050810; }}
#matrix {{ width:100%; height:520px; image-rendering:pixelated; cursor:crosshair; }}
#correspondence {{ width:100%; min-width:900px; }}
.legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:13px; margin:8px 0; }}
.swatch {{ display:inline-block; width:12px; height:12px; margin-right:5px; vertical-align:-1px; }}
.frame-grid {{ display:grid; grid-template-columns:repeat(5,minmax(160px,1fr)); gap:8px; }}
.frame-grid canvas {{ width:100%; }}
table {{ width:100%; border-collapse:collapse; }} th,td {{ padding:7px; border-top:1px solid #2f3b5b; text-align:right; }} th:first-child,td:first-child {{ text-align:left; }}
.note {{ border-left:4px solid #ff9d32; padding:10px; background:#172034; }}
@media(max-width:1050px) {{ .split {{ grid-template-columns:1fr; }} .frame-grid {{ grid-template-columns:repeat(2,1fr); }} }}
</style></head><body>
<h1>{html.escape(payload['title'])}</h1>
<p class="note">Orange is Dual-only; blue is Avg-only; green is common. Forced special-token blocks, including the mixed patch/special boundary block, are excluded. Because forcing happens after Top-K without replacement, effective Avg/Dual non-forced row counts can differ by one. Click the matrix to choose a Query block.</p>
<div class="controls">
 <label>Sparsity <select id="ratio"><option value="s80">80%</option><option value="s90">90%</option></select></label>
 <label>Layer <select id="layer">{layer_options}</select></label>
 <label>Head <select id="head"></select></label>
 <label>Query frame <select id="qframe"></select></label>
 <label>Query block <select id="qblock"></select></label>
 <label>Key frame <select id="kframe"></select></label>
 <label>Max arrows <input id="arrow-limit" type="number" min="2" max="30" value="12"></label>
 <label><input id="show-common" type="checkbox"> show common arrows</label>
</div>
<p id="status"></p>
<div class="split">
 <section class="panel"><h2>1. Global block-difference matrix</h2><canvas id="matrix" width="1000" height="520"></canvas></section>
 <section class="panel"><h2>2. Difference characteristics</h2><div id="stats"></div></section>
</div>
<section class="panel"><h2>3. Query–Key image-space correspondence</h2>
 <div class="legend"><span><i class="swatch" style="background:#ff931e"></i>Dual-only</span><span><i class="swatch" style="background:#3f8cff"></i>Avg-only</span><span><i class="swatch" style="background:#42c77a"></i>Common</span><span>line width = exact Dense attention mass</span></div>
 <canvas id="correspondence" width="1500" height="560"></canvas>
</section>
<section class="panel"><h2>4. Incoming difference heatmaps across all frames</h2><p>Orange means more Dual-only incoming block pairs; blue means more Avg-only. Intensity is the count across all Query blocks for the selected layer/head.</p><div id="heatmaps" class="frame-grid"></div></section>
<script type="application/json" id="payload">{data}</script>
<script>
const D=JSON.parse(document.getElementById('payload').textContent), G=D.geometry;
const C={{dual_only:'#ff931e',avg_only:'#3f8cff',common:'#42c77a'}};
const controls=Object.fromEntries(['ratio','layer','head','qframe','qblock','kframe','arrow-limit','show-common'].map(id=>[id,document.getElementById(id)]));
const images=[]; let loaded=0;
for(const src of D.frames){{const img=new Image();img.src=src;img.onload=()=>{{loaded++;if(loaded===D.frames.length)render();}};images.push(img);}}
function option(select,value,label,selected=false){{const item=document.createElement('option');item.value=value;item.textContent=label;item.selected=selected;select.appendChild(item);}}
function layerData(){{return D.ratios[controls.ratio.value].layers[controls.layer.value];}}
function rowData(){{return layerData().heads[Number(controls.head.value)].rows[Number(controls.qblock.value)];}}
function blockCells(block,size){{const cells=[];const start=block*size,end=Math.min(start+size,G.frames*G.patches_per_frame);for(let token=start;token<end;token++){{const frame=Math.floor(token/G.patches_per_frame),local=token%G.patches_per_frame;cells.push([frame,Math.floor(local/G.grid_width),local%G.grid_width]);}}return cells;}}
function blockFrames(block,size){{return [...new Set(blockCells(block,size).map(x=>x[0]))];}}
function primaryFrame(block,size){{const counts={{}};for(const [frame] of blockCells(block,size))counts[frame]=(counts[frame]||0)+1;return Number(Object.entries(counts).sort((a,b)=>b[1]-a[1])[0][0]);}}
function refreshHeads(){{const previous=Number(controls.head.value)||0;controls.head.replaceChildren();layerData().heads.forEach((_,i)=>option(controls.head,i,`Head ${{i}}`,i===previous));}}
function refreshFrames(){{const qPrev=Number(controls.qframe.value)||0,kPrev=Number(controls.kframe.value)||0;controls.qframe.replaceChildren();controls.kframe.replaceChildren();for(let i=0;i<G.frames;i++){{option(controls.qframe,i,`Frame ${{i}}`,i===qPrev);option(controls.kframe,i,`Frame ${{i}}`,i===kPrev);}}}}
function refreshQueryBlocks(preferred){{const frame=Number(controls.qframe.value),rows=layerData().query_blocks;const candidates=[];for(let q=0;q<rows;q++)if(blockFrames(q,G.q_block_size).includes(frame))candidates.push(q);controls.qblock.replaceChildren();for(const q of candidates){{const diff=(()=>{{const r=layerData().heads[Number(controls.head.value)].rows[q];return r.dual_only.length+r.avg_only.length;}})();option(controls.qblock,q,`Q${{q}} · ${{diff}} differences`,q===preferred);}}if(!candidates.includes(Number(controls.qblock.value)))controls.qblock.value=String(candidates.sort((a,b)=>{{const rows=layerData().heads[Number(controls.head.value)].rows;return rows[b].dual_only.length+rows[b].avg_only.length-rows[a].dual_only.length-rows[a].avg_only.length;}})[0]);}}
function bestKeyFrame(){{const scores=new Array(G.frames).fill(0),row=rowData();for(const cat of ['dual_only','avg_only'])for(const [k,mass] of row[cat])for(const frame of blockFrames(k,G.k_block_size))scores[frame]+=1+mass;return scores.indexOf(Math.max(...scores));}}
function chooseBestKeyFrame(){{controls.kframe.value=String(bestKeyFrame());}}
function drawMatrix(){{const canvas=document.getElementById('matrix'),ctx=canvas.getContext('2d'),layer=layerData(),rows=layer.heads[Number(controls.head.value)].rows;ctx.fillStyle='#080c16';ctx.fillRect(0,0,canvas.width,canvas.height);const cw=canvas.width/layer.key_blocks,ch=canvas.height/layer.query_blocks;for(let q=0;q<rows.length;q++)for(const category of ['common','avg_only','dual_only']){{ctx.fillStyle=C[category];for(const [k] of rows[q][category])ctx.fillRect(k*cw,q*ch,Math.max(1,cw),Math.max(1,ch));}}ctx.strokeStyle='rgba(255,255,255,.32)';ctx.lineWidth=1;for(let frame=1;frame<G.frames;frame++){{const x=frame*G.patches_per_frame/G.k_block_size*cw,y=frame*G.patches_per_frame/G.q_block_size*ch;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,canvas.height);ctx.stroke();ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(canvas.width,y);ctx.stroke();}}const q=Number(controls.qblock.value);ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(0,q*ch,canvas.width,ch);}}
function canvasCell(ctx,frame,row,col,x0,y0,w,h,color,alpha=.48){{const cw=w/G.grid_width,ch=h/G.grid_height;ctx.globalAlpha=alpha;ctx.fillStyle=color;ctx.fillRect(x0+col*cw,y0+row*ch,cw+.4,ch+.4);ctx.globalAlpha=1;}}
function centroid(block,size,frame,x0,y0,w,h){{const cells=blockCells(block,size).filter(x=>x[0]===frame);if(!cells.length)return null;const col=cells.reduce((s,x)=>s+x[2]+.5,0)/cells.length,row=cells.reduce((s,x)=>s+x[1]+.5,0)/cells.length;return [x0+col*w/G.grid_width,y0+row*h/G.grid_height];}}
function drawGrid(ctx,x0,y0,w,h){{ctx.strokeStyle='rgba(255,255,255,.16)';ctx.lineWidth=.5;for(let c=0;c<=G.grid_width;c++){{const x=x0+c*w/G.grid_width;ctx.beginPath();ctx.moveTo(x,y0);ctx.lineTo(x,y0+h);ctx.stroke();}}for(let r=0;r<=G.grid_height;r++){{const y=y0+r*h/G.grid_height;ctx.beginPath();ctx.moveTo(x0,y);ctx.lineTo(x0+w,y);ctx.stroke();}}}}
function drawArrow(ctx,a,b,color,width){{ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=width;ctx.globalAlpha=.82;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();const angle=Math.atan2(b[1]-a[1],b[0]-a[0]),size=5+width;ctx.beginPath();ctx.moveTo(...b);ctx.lineTo(b[0]-size*Math.cos(angle-.45),b[1]-size*Math.sin(angle-.45));ctx.lineTo(b[0]-size*Math.cos(angle+.45),b[1]-size*Math.sin(angle+.45));ctx.closePath();ctx.fill();ctx.globalAlpha=1;}}
function drawCorrespondence(){{const canvas=document.getElementById('correspondence'),ctx=canvas.getContext('2d'),qf=Number(controls.qframe.value),kf=Number(controls.kframe.value),q=Number(controls.qblock.value),row=rowData();const gap=90,w=(canvas.width-gap-40)/2,h=w*G.height/G.width,y=48,x1=10,x2=x1+w+gap;canvas.height=Math.ceil(h+70);ctx.fillStyle='#070b13';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#eef2ff';ctx.font='22px system-ui';ctx.fillText(`Query frame ${{qf}} · Q${{q}}`,x1,30);ctx.fillText(`Key frame ${{kf}}`,x2,30);ctx.drawImage(images[qf],x1,y,w,h);ctx.drawImage(images[kf],x2,y,w,h);drawGrid(ctx,x1,y,w,h);drawGrid(ctx,x2,y,w,h);for(const [,r,c] of blockCells(q,G.q_block_size).filter(x=>x[0]===qf))canvasCell(ctx,qf,r,c,x1,y,w,h,'#20d6d0',.48);const entries=[];for(const cat of ['dual_only','avg_only','common']){{if(cat==='common'&&!controls['show-common'].checked)continue;for(const pair of row[cat])if(blockFrames(pair[0],G.k_block_size).includes(kf))entries.push([cat,pair[0],pair[1]]);}}entries.sort((a,b)=>b[2]-a[2]);const shown=entries.slice(0,Number(controls['arrow-limit'].value));for(const [cat,k] of shown)for(const [,r,c] of blockCells(k,G.k_block_size).filter(x=>x[0]===kf))canvasCell(ctx,kf,r,c,x2,y,w,h,C[cat],.42);const start=centroid(q,G.q_block_size,qf,x1,y,w,h),maxMass=Math.max(...shown.map(x=>x[2]),1e-8);for(const [cat,k,mass] of shown){{const end=centroid(k,G.k_block_size,kf,x2,y,w,h);if(start&&end)drawArrow(ctx,start,end,C[cat],1+5*Math.sqrt(mass/maxMass));}}}}
function aggregateStats(){{const layer=layerData(),head=layer.heads[Number(controls.head.value)],groups={{dual_only:[],avg_only:[],common:[]}};for(let q=0;q<head.rows.length;q++)for(const cat of Object.keys(groups))for(const [k,mass] of head.rows[q][cat])groups[cat].push({{k,mass,cross:primaryFrame(q,G.q_block_size)!==primaryFrame(k,G.k_block_size)}});return groups;}}
function mean(values){{return values.length?values.reduce((a,b)=>a+b,0)/values.length:0;}}
function drawStats(){{const groups=aggregateStats();const labels={{dual_only:'Dual-only',avg_only:'Avg-only',common:'Common'}};let body='';for(const cat of ['dual_only','avg_only','common']){{const g=groups[cat];body+=`<tr><td style="color:${{C[cat]}}">${{labels[cat]}}</td><td>${{g.length}}</td><td>${{mean(g.map(x=>x.mass)).toExponential(3)}}</td><td>${{mean(g.map(x=>D.block_stats.texture_std[x.k])).toFixed(4)}}</td><td>${{mean(g.map(x=>D.block_stats.edge_energy[x.k])).toFixed(4)}}</td><td>${{(100*mean(g.map(x=>x.cross?1:0))).toFixed(1)}}%</td></tr>`;}}document.getElementById('stats').innerHTML=`<table><thead><tr><th>group</th><th>pairs</th><th>Dense mass</th><th>texture σ</th><th>edge energy</th><th>cross-frame</th></tr></thead><tbody>${{body}}</tbody></table><p>Statistics aggregate all Query rows for the selected layer/head. Texture and edge values are measured on the exact preprocessed Key patches.</p>`;}}
function drawHeatmaps(){{const target=document.getElementById('heatmaps');target.replaceChildren();const groups=aggregateStats(),net=new Array(layerData().key_blocks).fill(0);for(const item of groups.dual_only)net[item.k]++;for(const item of groups.avg_only)net[item.k]--;const scale=Math.max(...net.map(Math.abs),1);for(let frame=0;frame<G.frames;frame++){{const wrap=document.createElement('div'),label=document.createElement('p'),canvas=document.createElement('canvas');label.textContent=`Frame ${{frame}}`;canvas.width=G.width;canvas.height=G.height;wrap.append(label,canvas);target.appendChild(wrap);const ctx=canvas.getContext('2d');ctx.drawImage(images[frame],0,0,G.width,G.height);for(let k=0;k<net.length;k++)if(net[k])for(const [,r,c] of blockCells(k,G.k_block_size).filter(x=>x[0]===frame))canvasCell(ctx,frame,r,c,0,0,G.width,G.height,net[k]>0?C.dual_only:C.avg_only,.12+.55*Math.abs(net[k])/scale);}}}}
function updateStatus(){{const r=rowData(),ratio=D.ratios[controls.ratio.value],avg=r.common.length+r.avg_only.length,dual=r.common.length+r.dual_only.length;document.getElementById('status').textContent=`requested ${{(100*ratio.requested_sparsity).toFixed(0)}}% · actual Avg ${{(100*ratio.actual_sparsity.avg).toFixed(2)}}% / Dual ${{(100*ratio.actual_sparsity.dual).toFixed(2)}}% · current row: Dual-only ${{r.dual_only.length}}, Avg-only ${{r.avg_only.length}}, common ${{r.common.length}} · effective non-forced selections Avg ${{avg}} / Dual ${{dual}}`;}}
function render(){{if(loaded<D.frames.length)return;drawMatrix();drawCorrespondence();drawStats();drawHeatmaps();updateStatus();}}
function fullRefresh(){{refreshHeads();refreshFrames();refreshQueryBlocks();chooseBestKeyFrame();render();}}
controls.ratio.addEventListener('change',fullRefresh);controls.layer.addEventListener('change',fullRefresh);controls.head.addEventListener('change',()=>{{refreshQueryBlocks();chooseBestKeyFrame();render();}});controls.qframe.addEventListener('change',()=>{{refreshQueryBlocks();chooseBestKeyFrame();render();}});controls.qblock.addEventListener('change',()=>{{chooseBestKeyFrame();render();}});controls.kframe.addEventListener('change',render);controls['arrow-limit'].addEventListener('change',render);controls['show-common'].addEventListener('change',render);
document.getElementById('matrix').addEventListener('click',event=>{{const canvas=event.currentTarget,rect=canvas.getBoundingClientRect(),q=Math.min(layerData().query_blocks-1,Math.floor((event.clientY-rect.top)/rect.height*layerData().query_blocks));controls.qframe.value=String(primaryFrame(q,G.q_block_size));refreshQueryBlocks(q);controls.qblock.value=String(q);chooseBestKeyFrame();render();}});
const R=D.recommended||{{ratio:'s80',layer:D.layer_ids[0],head:0,query_block:0}};controls.ratio.value=R.ratio;controls.layer.value=String(R.layer);refreshHeads();refreshFrames();controls.qframe.value=String(primaryFrame(R.query_block,G.q_block_size));refreshQueryBlocks(R.query_block);controls.qblock.value=String(R.query_block);chooseBestKeyFrame();render();
</script></body></html>""",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-result-dir", type=Path, required=True)
    parser.add_argument("--sample-id", default="nrgbd_green_room_10f")
    parser.add_argument("--output-name", default="block_explorer_green_room")
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument("--ratios", nargs="+", type=float, default=(0.8, 0.9))
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = args.parent_result_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample = next((item for item in manifest["samples"] if item["id"] == args.sample_id), None)
    if sample is None:
        raise ValueError(f"Sample {args.sample_id!r} is absent from the parent viewer")
    image_paths = [
        Path(line)
        for line in (args.parent_result_dir / sample["directory"] / "inputs.txt")
        .read_text(encoding="utf-8").splitlines()
        if line
    ]
    output_dir = args.parent_result_dir / args.output_name
    output_dir.mkdir(parents=True, exist_ok=args.overwrite)

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    torch.manual_seed(7)
    images = load_and_preprocess_images([str(path) for path in image_paths], mode="crop").to(args.device)
    dtype = resolve_dtype(args.dtype, args.device)
    print(f"Loading {args.checkpoint} on {args.device}", flush=True)
    model = load_model(args.checkpoint, args.device)
    global_layers = len(model.aggregator.global_blocks)
    layer_ids = args.layers or sorted({0, global_layers // 2, global_layers - 1})
    if any(layer < 0 or layer >= global_layers for layer in layer_ids):
        raise ValueError(f"Layer IDs must be within [0, {global_layers - 1}]")
    patch_size = 14
    frames, _, height, width = images.shape
    grid_height, grid_width = height // patch_size, width // patch_size
    patches_per_frame = grid_height * grid_width
    special_tokens = 5
    tokens_per_frame = patches_per_frame + special_tokens
    q_block_size, k_block_size = 128, 64
    selectable_key_blocks = frames * patches_per_frame // k_block_size

    print(f"Capturing Dense Q/K at layers {layer_ids}", flush=True)
    captured = capture_dense_qk(model, images, layer_ids, args.device, dtype)
    masses = {}
    for layer_id in layer_ids:
        print(f"Computing exact Dense block mass for layer {layer_id}", flush=True)
        masses[layer_id] = exact_dense_block_mass(
            captured.pop(layer_id), frames=frames, tokens_per_frame=tokens_per_frame,
            special_tokens=special_tokens, q_block_size=q_block_size,
            k_block_size=k_block_size, device=args.device,
        )

    masks: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    actual_sparsity: dict[str, dict[str, float]] = {}
    for ratio in args.ratios:
        key = f"s{round(100 * ratio)}"
        masks[key] = {}
        actual_sparsity[key] = {}
        for label, pool_mode in (("avg", "avg"), ("dual", "dual_budget")):
            print(f"Capturing {key}/{label} masks", flush=True)
            masks[key][label], actual_sparsity[key][label] = capture_sparse_masks(
                model, images, ratio=ratio, pool_mode=pool_mode, layer_ids=layer_ids,
                selectable_key_blocks=selectable_key_blocks,
                device=args.device, dtype=dtype,
            )

    frame_names, image_array = write_processed_frames(images, output_dir)
    payload = build_payload(
        sample=sample, frame_names=frame_names, image_array=image_array,
        ratios=args.ratios, layer_ids=layer_ids, masses=masses, masks=masks,
        actual_sparsity=actual_sparsity, patch_size=patch_size,
        q_block_size=q_block_size, k_block_size=k_block_size,
    )
    write_json_atomic(output_dir / "data.json", payload)
    write_report(output_dir / "report.txt", payload)
    write_explorer(output_dir / "index.html", payload)
    sample["block_explorer"] = f"{args.output_name}/index.html"
    write_json_atomic(manifest_path, manifest)
    write_viewer(args.parent_result_dir / "index.html", manifest)
    print(f"Explorer: {(output_dir / 'index.html').resolve()}", flush=True)


if __name__ == "__main__":
    main()
