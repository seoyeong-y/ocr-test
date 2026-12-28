"""Local web UI for trying Korean handwritten text recognition."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import statistics
import time
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from rapidocr import RapidOCR
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("ko_handwriting_ocr")
logger.setLevel(logging.INFO)
if not logger.handlers:
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(log_handler)
    logger.propagate = False

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
MODEL_DIR = BASE_DIR / "models" / "handwriting"
MODEL_PATH = MODEL_DIR / "inference.onnx"
DICT_PATH = MODEL_DIR / "model" / "ppocrv5_korean_dict.txt"
OCR_MODEL = "korean-handwriting-rec (ONNX)"
OLLAMA_QWEN_MODEL = "qwen3.5:0.8b"
OLLAMA_KO_HAND_MODEL = "ko-hand-ocr-vl"
OLLAMA_GEMMA_MODEL = "gemma3:4b"

app = FastAPI(title="한글 필기체 OCR 확인")
if not MODEL_PATH.is_file() or not DICT_PATH.is_file():
    raise RuntimeError(f"한국어 필기체 모델 파일이 없습니다: {MODEL_PATH} / {DICT_PATH}")
ocr = RapidOCR(params={"Rec.model_path": str(MODEL_PATH), "Rec.rec_keys_path": str(DICT_PATH)})
_paddle_ocr: dict[str, object] = {}


def call_clova_ocr(image_path: Path, filename: str) -> dict:
    """Send one PNG image to the user's CLOVA OCR General endpoint."""
    invoke_url = os.getenv("CLOVA_OCR_INVOKE_URL", "").strip()
    secret = os.getenv("CLOVA_OCR_SECRET", "").strip()
    if not invoke_url or not secret:
        raise RuntimeError(
            "CLOVA OCR 설정이 없습니다. 프로젝트 .env에 CLOVA_OCR_INVOKE_URL과 CLOVA_OCR_SECRET을 입력하고 서버를 다시 시작하세요."
        )
    if not urlsplit(invoke_url).path.rstrip("/").endswith("/general"):
        raise RuntimeError(
            "General OCR URL이 아닙니다. General 도메인의 API Gateway Invoke URL(/general로 끝나는 주소)을 .env에 입력하세요."
        )

    message = {
        "version": "V2",
        "requestId": str(uuid.uuid4()),
        "timestamp": int(time.time() * 1000),
        "lang": "ko",
        "images": [{"format": "png", "name": Path(filename).stem or "region"}],
    }
    with image_path.open("rb") as image_file:
        response = requests.post(
            invoke_url,
            headers={"X-OCR-SECRET": secret},
            data={"message": json.dumps(message, ensure_ascii=False)},
            files={"file": (image_path.name, image_file, "image/png")},
            timeout=60,
        )
    if not response.ok:
        raise RuntimeError(f"CLOVA OCR API 오류 (HTTP {response.status_code}): {response.text[:500]}")
    payload = response.json()
    images = payload.get("images") or []
    if not images or images[0].get("inferResult") != "SUCCESS":
        message = images[0].get("message", "응답에 인식 결과가 없습니다.") if images else "응답에 images 결과가 없습니다."
        raise RuntimeError(f"CLOVA OCR 인식 실패: {message}")
    fields = images[0].get("fields") or []
    return {
        "txts": [field.get("inferText", "") for field in fields if field.get("inferText")],
        "scores": [field.get("inferConfidence") for field in fields if field.get("inferText")],
    }


def call_ollama_vl(image_path: Path, model_name: str) -> dict:
    """Run a local vision-language model through Ollama."""
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    try:
        image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        response = requests.post(
            f"{host}/api/generate",
            json={
                "model": model_name,
                "prompt": "이미지에 적힌 글자만 OCR 해 주세요. 원래 줄바꿈을 유지하고, 설명이나 추측은 덧붙이지 마세요.",
                "images": [image_data],
                "stream": False,
                "options": {"temperature": 0, "num_predict": 512},
            },
            timeout=(10, 600),
        )
    except requests.ConnectTimeout as exc:
        raise RuntimeError("Ollama 연결 시간이 초과됐습니다. Ollama 서버 상태를 확인하세요.") from exc
    except requests.ConnectionError as exc:
        raise RuntimeError("Ollama 로컬 서버에 연결할 수 없습니다. Ollama가 127.0.0.1:11434에서 실행 중인지 확인하세요.") from exc
    except requests.ReadTimeout as exc:
        raise RuntimeError("Ollama에 연결됐지만 10분 안에 추론이 끝나지 않았습니다. 더 작은 영역으로 다시 시도해 주세요.") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama 요청 실패: {type(exc).__name__}") from exc
    if not response.ok:
        raise RuntimeError(f"Ollama 오류 (HTTP {response.status_code}): {response.text[:500]}")
    text = response.json().get("response", "").strip()
    return {"txts": [text] if text else [], "scores": []}


def get_paddle_ocr(engine: str):
    """Load the Korean PP-OCRv5 model on demand."""
    if engine not in _paddle_ocr:
        from paddleocr import PaddleOCR

        _paddle_ocr[engine] = PaddleOCR(
            lang="korean",
            ocr_version="PP-OCRv5",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    return _paddle_ocr[engine]

PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>한글 필기체 OCR 확인</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,'Apple SD Gothic Neo',sans-serif;max-width:900px;margin:48px auto;padding:0 20px;color:#172033;background:#f7f8fb}
.card{background:white;border:1px solid #e2e6ef;border-radius:16px;padding:24px;margin:18px 0;box-shadow:0 4px 18px #1720330a}
h1{margin-bottom:8px}.muted{color:#667085}.drop{border:2px dashed #aab5c7;border-radius:12px;padding:32px;text-align:center;background:#fbfcff}
button{border:0;border-radius:9px;background:#2457d6;color:white;padding:11px 18px;font-size:15px;cursor:pointer}button.secondary{background:#344054}button:disabled{opacity:.55}
textarea{width:100%;min-height:420px;box-sizing:border-box;border:1px solid #d8deea;border-radius:10px;padding:14px;font:15px/1.65 inherit;white-space:pre-wrap}
img{display:block;max-width:100%;max-height:520px;margin:16px auto 0;border-radius:8px}.stats{display:flex;gap:18px;flex-wrap:wrap;color:#344054}
#previewWrap{position:relative;display:inline-block;width:fit-content;max-width:100%;margin:16px auto 0;line-height:0;touch-action:none;cursor:crosshair;user-select:none}
#previewWrap[hidden]{display:none}
#preview{display:block;width:auto;height:auto;max-width:100%;max-height:520px;margin:0;border-radius:8px;pointer-events:none}
#selectionLayer{position:absolute;inset:0;pointer-events:none}
.selection-region{position:absolute;border:2px solid #2457d6;background:#2457d633;box-sizing:border-box}
.selection-region span{position:absolute;left:-2px;top:-24px;padding:3px 7px;border-radius:5px;background:#2457d6;color:white;font:12px/1.2 sans-serif;white-space:nowrap}
#selectionHint{font-size:13px;color:#667085;margin:8px 0 0;line-height:1.6}
#status{margin-top:14px;color:#344054}label{cursor:pointer}
</style></head><body>
<h1>한글 필기체 OCR 확인</h1><p class="muted">사진에서 한글 필기체를 로컬 OCR 모델로 읽습니다. 이미지는 이 컴퓨터에서 처리됩니다.</p>
<section class="card"><form id="form"><div class="drop"><label>이미지 선택<br><input id="image" name="image" type="file" accept="image/*" required></label><p class="muted">JPG, PNG, TIFF, BMP, WEBP</p></div><div id="previewWrap" hidden><img id="preview" alt="OCR할 영역을 드래그해서 선택하세요"><div id="selectionLayer"></div></div><p id="selectionHint" hidden>이미지에서 인식할 칸을 여러 개 드래그해 선택하세요. 선택하지 않으면 전체 이미지를 인식합니다.<br><button id="undoSelection" type="button">마지막 영역 취소</button> <button id="clearSelection" type="button">전체 선택 해제</button> <span id="selectionCount"></span></p><p><button id="submit" type="submit" data-engine="handwriting">필기체 OCR</button> <button id="paddleKoSubmit" class="secondary" type="submit" data-engine="paddle_ko">PaddleOCR 한국어 전용</button> <button id="koHandSubmit" class="secondary" type="submit" data-engine="ollama_ko_hand">ko-hand-ocr-vl (Ollama 로컬)</button> <button id="qwenSubmit" class="secondary" type="submit" data-engine="ollama_qwen">Qwen3.5-0.8B (Ollama 공식)</button> <button id="gemmaSubmit" class="secondary" type="submit" data-engine="ollama_gemma">Gemma 3 4B (Ollama 공식)</button> <button id="clovaSubmit" class="secondary" type="submit" data-engine="clova">CLOVA OCR General</button></p></form><div id="status"></div></section>
<section class="card" id="result" hidden><h2>인식 결과</h2><div class="stats"><span id="elapsed"></span><span id="confidence"></span><span id="lines"></span></div><p class="muted">아래 텍스트는 바로 복사하거나 수정해 비교할 수 있습니다.</p><textarea id="text" spellcheck="false"></textarea></section>
<script>
const form=document.querySelector('#form'), input=document.querySelector('#image'), buttons=[...form.querySelectorAll('button[type="submit"]')];
const preview=document.querySelector('#preview'), previewWrap=document.querySelector('#previewWrap');
const selectionLayer=document.querySelector('#selectionLayer'), selectionHint=document.querySelector('#selectionHint');
const selectionCount=document.querySelector('#selectionCount');
let selectedRects=[], activeRect=null, dragStart=null, imageUrl=null;
const pointInPreview=e=>{const rect=preview.getBoundingClientRect();return {x:Math.max(0,Math.min(rect.width,e.clientX-rect.left)),y:Math.max(0,Math.min(rect.height,e.clientY-rect.top))};};
const renderSelections=()=>{selectionLayer.replaceChildren();[...selectedRects,...(activeRect?[activeRect]:[])].forEach((rect,index)=>{const box=document.createElement('div');box.className='selection-region';box.style.left=rect.x+'px';box.style.top=rect.y+'px';box.style.width=rect.width+'px';box.style.height=rect.height+'px';const label=document.createElement('span');label.textContent=`영역 ${index+1}`;box.append(label);selectionLayer.append(box);});selectionCount.textContent=`선택한 영역 ${selectedRects.length}개`;selectionHint.hidden=!preview.src;};
input.addEventListener('change',()=>{const file=input.files[0];if(!file)return;if(imageUrl)URL.revokeObjectURL(imageUrl);imageUrl=URL.createObjectURL(file);selectedRects=[];activeRect=null;previewWrap.hidden=false;document.querySelector('#result').hidden=true;document.querySelector('#status').textContent='이미지를 불러오는 중…';preview.onload=()=>{renderSelections();document.querySelector('#status').textContent='원하는 칸을 드래그해 선택하세요.';};preview.onerror=()=>{previewWrap.hidden=true;document.querySelector('#status').textContent='이미지 미리보기를 열지 못했습니다. JPG 또는 PNG 이미지를 선택해 주세요.';};preview.src=imageUrl;});
previewWrap.addEventListener('pointerdown',e=>{if(previewWrap.hidden)return;e.preventDefault();dragStart=pointInPreview(e);activeRect={x:dragStart.x,y:dragStart.y,width:0,height:0};previewWrap.setPointerCapture(e.pointerId);renderSelections();});
previewWrap.addEventListener('pointermove',e=>{if(!dragStart)return;const point=pointInPreview(e);activeRect={x:Math.min(dragStart.x,point.x),y:Math.min(dragStart.y,point.y),width:Math.abs(point.x-dragStart.x),height:Math.abs(point.y-dragStart.y)};renderSelections();});
previewWrap.addEventListener('pointerup',()=>{dragStart=null;if(activeRect&&activeRect.width>=8&&activeRect.height>=8)selectedRects.push(activeRect);activeRect=null;renderSelections();});
previewWrap.addEventListener('pointercancel',()=>{dragStart=null;activeRect=null;renderSelections();});
document.querySelector('#undoSelection').addEventListener('click',()=>{selectedRects.pop();renderSelections();});
document.querySelector('#clearSelection').addEventListener('click',()=>{selectedRects=[];renderSelections();});
const cropFile=(rect,index)=>new Promise((resolve,reject)=>{const scaleX=preview.naturalWidth/preview.clientWidth,scaleY=preview.naturalHeight/preview.clientHeight;const sx=Math.max(0,Math.round(rect.x*scaleX)),sy=Math.max(0,Math.round(rect.y*scaleY));const sw=Math.min(preview.naturalWidth-sx,Math.max(1,Math.round(rect.width*scaleX))),sh=Math.min(preview.naturalHeight-sy,Math.max(1,Math.round(rect.height*scaleY)));const canvas=document.createElement('canvas');canvas.width=sw;canvas.height=sh;const context=canvas.getContext('2d');if(!context){reject(new Error('이미지 자르기를 시작할 수 없습니다.'));return;}context.drawImage(preview,sx,sy,sw,sh,0,0,sw,sh);canvas.toBlob(blob=>blob?resolve(new File([blob],`region-${index+1}.jpg`,{type:'image/jpeg'})):reject(new Error('선택 영역 이미지를 만들지 못했습니다.')),'image/jpeg',0.95);});
form.addEventListener('submit',async e=>{e.preventDefault();if(!input.files.length)return;const engine=e.submitter?.dataset.engine||'handwriting',clicked=e.submitter||buttons[0];buttons.forEach(button=>button.disabled=true);document.querySelector('#status').textContent=`${clicked.textContent} · `+(selectedRects.length?`선택한 ${selectedRects.length}개 영역을 분석하고 있습니다…`:'전체 이미지를 분석하고 있습니다…');try{const files=selectedRects.length?await Promise.all(selectedRects.map(cropFile)): [input.files[0]];const data=new FormData();data.append('engine',engine);files.forEach(file=>data.append('images',file));const response=await fetch('/api/ocr',{method:'POST',body:data});const result=await response.json();if(!response.ok)throw new Error(result.detail||'OCR 요청 실패');document.querySelector('#text').value=result.results.map((region,index)=>`[영역 ${index+1}]\n${region.text||'인식된 글자가 없습니다.'}`).join('\n\n');document.querySelector('#elapsed').textContent=`처리 시간 ${result.elapsed_seconds}초`;document.querySelector('#confidence').textContent=result.avg_confidence===null?'신뢰도 제공 안 됨':`평균 신뢰도 ${(result.avg_confidence*100).toFixed(1)}%`;document.querySelector('#lines').textContent=`인식 줄 ${result.line_count}개 · 영역 ${result.results.length}개`;document.querySelector('#result').hidden=false;document.querySelector('#status').textContent=`${clicked.textContent} 완료`;}catch(err){document.querySelector('#status').textContent='오류: '+err.message;}finally{buttons.forEach(button=>button.disabled=false);}});
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


@app.post("/api/ocr")
async def recognize(images: list[UploadFile] = File(...), engine: str = Form("handwriting")) -> dict:
    request_started = time.perf_counter()
    if engine not in {"handwriting", "paddle_ko", "ollama_ko_hand", "ollama_qwen", "ollama_gemma", "clova"}:
        raise HTTPException(status_code=400, detail="지원하지 않는 OCR 엔진입니다.")
    engine_name = {
        "handwriting": OCR_MODEL,
        "paddle_ko": "PaddleOCR 한국어 전용 (korean_PP-OCRv5_mobile_rec)",
        "ollama_ko_hand": f"Ollama {OLLAMA_KO_HAND_MODEL} (VL)",
        "ollama_qwen": f"Ollama {OLLAMA_QWEN_MODEL} (base VL)",
        "ollama_gemma": f"Ollama {OLLAMA_GEMMA_MODEL} (vision)",
        "clova": "NAVER CLOVA OCR General",
    }[engine]
    if not images or len(images) > 20:
        raise HTTPException(status_code=400, detail="이미지는 한 번에 1개부터 20개 영역까지 처리할 수 있습니다.")

    allowed = {"image/jpeg", "image/png", "image/tiff", "image/bmp", "image/webp"}
    region_results: list[dict] = []
    all_scores: list[float] = []
    total_lines = 0

    for region_index, image in enumerate(images, start=1):
        filename = image.filename or f"region-{region_index}"
        logger.info("OCR 영역 요청 수신: region=%d filename=%s content_type=%s", region_index, filename, image.content_type)
        if image.content_type not in allowed:
            logger.warning("OCR 요청 거부: 지원하지 않는 형식 filename=%s content_type=%s", filename, image.content_type)
            raise HTTPException(status_code=415, detail="지원하는 이미지 형식(JPG, PNG, TIFF, BMP, WEBP)을 올려주세요.")
        raw = await image.read()
        if len(raw) > 20 * 1024 * 1024:
            logger.warning("OCR 요청 거부: 파일 크기 초과 filename=%s size_bytes=%d", filename, len(raw))
            raise HTTPException(status_code=413, detail="이미지는 20MB 이하로 올려주세요.")
        try:
            decoded = Image.open(io.BytesIO(raw))
            decoded.verify()
            decoded = Image.open(io.BytesIO(raw)).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning("OCR 요청 거부: 이미지 디코딩 실패 filename=%s error=%s", filename, exc)
            raise HTTPException(status_code=400, detail="이미지를 읽을 수 없습니다.") from exc

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp:
                temp_path = Path(temp.name)
            decoded.save(temp_path, format="PNG")
            logger.info(
                "OCR 추론 시작: engine=%s region=%d filename=%s image_size=%dx%d upload_size_bytes=%d",
                engine_name, region_index, filename, decoded.width, decoded.height, len(raw),
            )
            started = time.perf_counter()
            if engine == "paddle_ko":
                paddle_engine = get_paddle_ocr(engine)
                predictions = await run_in_threadpool(paddle_engine.predict, str(temp_path))
                prediction = predictions[0] if predictions else None
            elif engine == "clova":
                prediction = await run_in_threadpool(call_clova_ocr, temp_path, filename)
            elif engine in {"ollama_ko_hand", "ollama_qwen", "ollama_gemma"}:
                model_name = {
                    "ollama_ko_hand": OLLAMA_KO_HAND_MODEL,
                    "ollama_qwen": OLLAMA_QWEN_MODEL,
                    "ollama_gemma": OLLAMA_GEMMA_MODEL,
                }[engine]
                prediction = await run_in_threadpool(call_ollama_vl, temp_path, model_name)
            else:
                prediction = await run_in_threadpool(ocr, str(temp_path), use_cls=False)
            elapsed = time.perf_counter() - started
        except Exception as exc:
            logger.exception("OCR 추론 실패: engine=%s region=%d filename=%s", engine_name, region_index, filename)
            raise HTTPException(status_code=500, detail=f"OCR 실행 실패: {type(exc).__name__}: {exc}") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        if engine in {"clova", "ollama_ko_hand", "ollama_qwen", "ollama_gemma"} and prediction is not None:
            raw_texts = prediction.get("txts", [])
            raw_scores = prediction.get("scores", [])
        elif engine == "paddle_ko" and prediction is not None:
            payload = getattr(prediction, "json", {})
            if callable(payload):
                payload = payload()
            payload = payload.get("res", payload) if isinstance(payload, dict) else {}
            raw_texts = payload.get("rec_texts", [])
            raw_scores = payload.get("rec_scores", [])
        else:
            raw_texts = getattr(prediction, "txts", None) if prediction is not None else None
            raw_scores = getattr(prediction, "scores", None) if prediction is not None else None
        texts = list(raw_texts) if raw_texts is not None else []
        scores = list(raw_scores) if raw_scores is not None else []
        region_scores = [float(scores[i]) for i in range(min(len(texts), len(scores))) if scores[i] is not None]
        all_scores.extend(region_scores)
        region_text = "\n".join(str(text) for text in texts)
        lines = [line.strip() for line in region_text.splitlines() if line.strip()]
        total_lines += len(lines)
        region_results.append({
            "filename": filename,
            "text": region_text,
            "line_count": len(lines),
            "avg_confidence": statistics.mean(region_scores) if region_scores else None,
            "elapsed_seconds": round(elapsed, 3),
        })
        logger.info(
            "OCR 추론 완료: engine=%s region=%d line_count=%d elapsed_seconds=%.3f",
            engine_name, region_index, len(lines), elapsed,
        )

    logger.info(
        "OCR 요청 완료: engine=%s region_count=%d line_count=%d total_seconds=%.3f",
        engine_name, len(region_results), total_lines, time.perf_counter() - request_started,
    )
    return {
        "engine": engine_name,
        "results": region_results,
        "text": "\n\n".join(result["text"] for result in region_results),
        "line_count": total_lines,
        "avg_confidence": statistics.mean(all_scores) if all_scores else None,
        "elapsed_seconds": round(time.perf_counter() - request_started, 3),
    }
