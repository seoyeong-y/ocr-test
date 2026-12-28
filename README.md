# 한국어 필기체 OCR

필기체 OCR, PaddleOCR 한국어 전용 OCR, `ko-hand-ocr-vl`, Ollama 공식 라이브러리 Qwen3.5-0.8B와 Gemma 3 4B, CLOVA OCR을 버튼으로 비교합니다. 여러 칸을 선택하면 영역별로 처리합니다. CLOVA OCR은 NAVER Cloud API로 이미지를 보냅니다.

## 설치

Python 3.10 또는 3.11 가상환경을 권장합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

모델과 문자 사전을 받습니다.

```bash
hf download Rebeccaaaaaaaa/korean-handwriting-rec inference.onnx model/ppocrv5_korean_dict.txt --local-dir models/handwriting
```

이 모델은 PP-OCRv5 한국어 인식기에 한국어 필기체를 추가 학습한 모델입니다. 제작자가 공개한 자체 평가에서는 필기체 단어와 서식 인식이 기본 PP-OCRv5보다 개선됐다고 보고합니다. 실제 사진으로 품질을 확인하세요. [모델 및 평가](https://github.com/VerifiedIdiot/korean-handwriting-rec)

## 사진 OCR

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

`http://127.0.0.1:8000`을 열고 사진을 선택합니다. 원하는 칸을 여러 개 드래그해 지정한 다음 원하는 OCR 버튼을 누릅니다. 선택하지 않으면 사진 전체를 처리합니다.

### CLOVA OCR 설정

NAVER Cloud Platform에서 **CLOVA OCR General 도메인**의 API Gateway 연동을 설정한 뒤, General 도메인의 `Invoke URL`과 `Client Secret`을 가져옵니다. 템플릿 OCR의 `/infer` 주소와 Secret은 사용할 수 없습니다. 이 두 값은 필수입니다. API 요청에는 `X-OCR-SECRET` 헤더와 General OCR `message` 및 이미지 파일을 사용합니다. [공식 API 요청 형식](https://api.ncloud-docs.com/docs/ai-application-service-ocr-ocr)

프로젝트 폴더에서 예제 환경 파일을 복사합니다.

```bash
cp .env.example .env
```

`.env`에 발급받은 값을 입력합니다.

```dotenv
CLOVA_OCR_INVOKE_URL=https://발급된-General-Invoke-URL/general
CLOVA_OCR_SECRET=발급된-Client-Secret
```

콘솔에 표시된 General OCR 전체 `Invoke URL`을 그대로 입력하세요. 주소는 `/general`로 끝나야 합니다. `.env`는 Git에 올라가지 않도록 제외되어 있습니다. 값을 입력한 뒤 서버를 재시작하고 `CLOVA OCR General` 버튼을 누릅니다. 이미지가 네이버 클라우드 API로 전송됩니다. 선택 영역을 여러 개 지정하면 영역마다 API가 한 번씩 호출됩니다.

## 사용한 라이브러리와 모델

- **필기체 OCR**: RapidOCR와 ONNX Runtime으로 `Rebeccaaaaaaaa/korean-handwriting-rec`의 `inference.onnx` 모델을 실행합니다. 문자 사전은 `ppocrv5_korean_dict.txt`입니다.
- **PaddleOCR 한국어 전용**: PaddleOCR 3.x와 PaddlePaddle로 `PP-OCRv5_server_det` 탐지 모델 및 `korean_PP-OCRv5_mobile_rec` 한국어 인식 모델을 실행합니다.
- **CLOVA OCR**: NAVER Cloud CLOVA OCR General API를 호출합니다. 프로젝트 `.env`에 `CLOVA_OCR_INVOKE_URL`과 `CLOVA_OCR_SECRET`이 필요합니다.
- **Qwen3.5-0.8B (Ollama 공식)**: Ollama 라이브러리의 `qwen3.5:0.8b` 이미지 입력 모델을 호출합니다. `ollama pull qwen3.5:0.8b`로 설치합니다. Ollama 주소는 기본 `http://127.0.0.1:11434`이며 `OLLAMA_HOST`로 바꿀 수 있습니다.
- **Gemma 3 4B (Ollama 공식)**: 이미지 입력을 지원하는 공식 Ollama 모델 `gemma3:4b`를 호출합니다. `ollama pull gemma3:4b`로 설치합니다.
- **ko-hand-ocr-vl**: Ollama에 로컬 설치한 한국어 필기체 VL 모델 `ko-hand-ocr-vl`을 호출합니다.

## 폴더 평가

이미지마다 정답 텍스트가 있으면 `ground_truth.csv`를 준비합니다. `file`은 입력 폴더 기준 상대 경로입니다.

```csv
file,ground_truth
form_001.jpg,"신청인 홍길동 주소 서울특별시 중구 ..."
form_002.png,"전기사용 신청서 고객번호 123456"
```

```bash
python evaluate_ocr.py --input samples --output results --ground-truth ground_truth.csv
```

`results/results.csv`, `results/results.json`, `results/summary.json`에 결과를 저장합니다.

## AI Hub 다양한 형태의 한글 문자 OCR 데이터 준비 (dataSetSn=91)

AI Hub에서 **다양한 형태의 한글 문자 OCR** 샘플 또는 승인된 데이터를 내려받아 압축을 푼 뒤, 이미지와 JSON 라벨이 들어 있는 최상위 폴더를 지정합니다. 아래 명령은 손글씨 낱글자·단어 이미지를 PaddleOCR 인식 학습 목록으로 정리합니다. 이 데이터는 이미 잘린 문자 이미지이므로 검출 학습 라벨은 만들지 않습니다.

```bash
python prepare_aihub_handwriting.py /경로/한글문자OCR
```

기본 검증 비율은 10%입니다. 작성자 ID가 라벨에 있으면 작성자별로 학습/검증을 분리해 같은 사람의 글씨가 양쪽에 섞이는 일을 줄입니다. 출력 파일은 `rec_gt_train.txt`, `rec_gt_val.txt`입니다. 이미지 경로는 원본 위치를 가리키므로 데이터 폴더를 이동하지 않습니다.

```bash
python prepare_aihub_handwriting.py /경로/한글문자OCR --output train_data/aihub91_handwriting --val-ratio 0.1
```

필요하면 원본 이미지도 출력 폴더로 복사합니다.

```bash
python prepare_aihub_handwriting.py /경로/한글문자OCR --copy-images
```

이 단계는 **데이터 변환까지만** 합니다. 실제 학습에는 PaddleOCR 학습 설정과 사전학습 가중치가 별도로 필요합니다. 샘플 JSON 구조가 문서 설명과 다르면 변환기를 조정한 뒤 현재 앱의 `korean_PP-OCRv5_mobile_rec`에 맞는 인식 설정을 연결합니다. 91번 데이터는 손글씨 글자·단어와 인쇄체 데이터를 함께 제공하므로, 변환기는 손글씨(`Output=hw`)만 포함합니다.
