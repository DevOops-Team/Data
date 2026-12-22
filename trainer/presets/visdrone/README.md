# YOLO26n · VisDrone 프리셋 (GPU-337 · GPU-383)

프론트 학습 이름에 `yolo`를 입력하면 `datasets/yolo26n-visdrone/v3/`의 모델·데이터·코드를 사용한다.
업로드 없이 다음 → 최종 확인 → 학습 시작을 누른다. EKS 생성과 실제 GPU 학습 검증은 별도이며 아직 수행하지 않았다.
Data trainer 이미지에 ultralytics 8.4.226과 checkpoint_artifacts 지원이 포함된 버전을 먼저 배포하고 Backend·Frontend를 반영해야 한다.

- 원본: [Ultralytics VisDrone](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/VisDrone.yaml), train 6,471장 / val 548장, 10개 클래스.
- 가중치: [공식 YOLO26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt).
- COCO 사전학습 가중치의 호환 층을 전이하고, 10클래스 출력 층은 seed 42로 초기화한다. 전체 모델은 2,538,260 params. 무작위 초기화 전체 학습과 구분한다.
- v3 학습 방식 (GPU-383): COCO 사전학습 모델 full fine-tuning을 ultralytics 표준 학습과 같게 한다. 공개 VisDrone YOLO26n
  (Hugging Face `dronefreak/visdrone-yolo26n`)이 ultralytics 기본값에서 바꾼 `imgsz 1280 · SGD · cos_lr · scale 0.3`만 바꾼다.
  - 입력 1280px letterbox, `YOLODataset` augmentation (mosaic 1.0 · 마지막 10 epoch mosaic 끔 · fliplr 0.5 · translate 0.1 · HSV)
  - SGD nesterov momentum 0.937, weight decay 5e-4는 conv weight에만 (정규화 층 weight · bias 제외), gradient clip 10
  - warmup(`warmup_steps`) 동안 bias lr 0.1 → lr0, 나머지 0 → lr0, momentum 0.8 → 0.937. 이후 cosine으로 lr0 → lr0 x 0.01
  - one2many/one2one 손실 비중을 epoch마다 0.8/0.2 → 0.1/0.9로 바꾼다 (v2는 고정이었다)
  - ultralytics는 배치 64까지 gradient를 모으지만 fit은 매 step 갱신하므로 손실을 `round(64 / 전체 배치)`배 한다 (근사)
  - 위 규칙은 모두 step 번호로 계산해 재개해도 같다. 학습 이미지는 임시 폴더에 풀고 DataLoader 워커(CPU 수 - 1, 최대 8)로 읽는다
- 기본값: full DDP / GPU 1개 / batch 8 / 100 epochs / lr 0.01 / warmup 2,400 step(batch 8 기준 약 3 epoch). UI에서 epochs·batch·lr·warmup·GPU 수를 조정할 수 있다.
- fit에 AMP가 없어 fp32로 학습한다. T4에서 1280px batch 8의 메모리 · 학습 시간은 아직 실측하지 않았다.
- JSONL은 이미지·박스·무시 영역 인덱스이며 원본 JPEG는 두 ZIP에서 읽는다. 기존 플랫폼 `text-jsonl`은 전송 컨테이너 식별자로 유지하고, 전용 train.py가 탐지 데이터를 읽는다.
- train/val 파일명이 겹치면 패키징 실패. val 전체는 학습 입력으로 사용하지 않는다.

## 패키징과 게시

로컬 Python 환경에 trainer 이미지와 같은 버전의 torch·ultralytics·safetensors가 필요하다.
원본 train/val ZIP과 yolo26n.pt를 downloads 디렉터리에 둔다.

```sh
python prepare.py --downloads /path/downloads --output /path/v3
python publish.py --root /path/v3 --bucket devoops-prod-ckpt-947027666399-us-east-2 --prefix datasets/yolo26n-visdrone/v3/ --profile devoops
```

시연용 v4는 `--layout demo`로 만든다. train · valid(val 548장) · test(test-dev 1,610장) 세 분할로 나누고, `code/train.py`에는
`demo_train.py`를 넣는다(학습 전후 비교 없음 · 세대 1 랭크 1에서 첫 step 15분 뒤 Xid 43 한 번). downloads에 `VisDrone2019-DET-test-dev.zip`이 더 필요하다.
S3에는 train만 올린다. valid · test는 `/path/v4-local/data`에 따로 쓰고 manifest에 넣지 않는다. 학습 Pod는 manifest의 파일을
시작할 때마다 전부 받으므로, 시연 학습에서 쓰지 않는 분할을 올리면 처음 시작과 복구 때마다 받는 시간만 늘어난다.
모델 묶음은 v3와 같은 바이트다. Backend `named_datasets`의 `yolo-demo`만 v4를 가리키고 `yolo`는 v3 그대로 둔다.

```sh
python prepare.py --downloads /path/downloads --output /path/v4 --layout demo
python publish.py --root /path/v4 --bucket devoops-prod-ckpt-947027666399-us-east-2 --prefix datasets/yolo26n-visdrone/v4/ --profile devoops
```

SHA256·크기·원본 장수를 검증한다. 각 객체를 S3에 올린 뒤 크기·SHA256 메타데이터를 확인하고 manifest를 마지막에 조건부 생성한다.
main PR의 `## 릴리스 노트`에는 `<type>: 요약`과 `Refs: GPU-n` 항목만 넣고, 그 섹션 안에 별도 설명 문장을 덧붙이지 않는다.

이미 게시한 버전은 덮어쓰지 않는다. v1 학습은 `/data`를 읽기 전용으로 마운트하지만 기존 코드는 baseline 이미지를 `/data/yolo-baseline`에 저장해 학습 시작 전에 실패했다. v2는 baseline 추론 결과를 임시 쓰기 경로에 보관하고 체크포인트로 복사한다. 모델과 데이터는 검증된 v1 객체와 바이트 단위로 동일하며, 수정된 `code/train.py`만 바뀐다. v3도 모델 · 데이터는 v2와 같은 바이트이고 `code/train.py`와 `model/config.json`(image_size 1280)만 다르다. Backend named_datasets는 v3로 지정한다.

## 전후 비교

학습 전에 val을 객체 수·파일명으로 정렬하고 0/25/50/75/100% 지점의 5장을 선택한다. 개선된 결과만 골라 재선택하지 않는다.
현재 5장의 객체 수는 1 / 39 / 65 / 93 / 317이다.
학습 전은 COCO 전이 후 10클래스 헤드를 초기화한 동일 모델이고, 학습 후는 마지막 optimizer step을 반영한 모델이다.
따라서 학습 전 결과를 공식 COCO 80클래스 모델의 성능으로 해석하지 않는다.

마지막 체크포인트에 `yolo-before-01.jpg`~`05.jpg`, `yolo-after-01.jpg`~`05.jpg`,
`yolo-before-metrics.json`, `yolo-after-metrics.json`, `yolo-comparison.json`을 `.done`보다 먼저 저장한다.
프론트 완료 화면에서 이미지 5쌍을 표시하고 모든 파일을 내려받을 수 있다. 체크포인트 승인·펜싱·재개는 기존 Session/fit 프로토콜을 따른다.

평가는 1280px letterbox 추론, confidence 0.25 / class-aware IoU 0.5의 일대일 매칭으로 TP·FP·FN·recall과 FP/(TP+FP)를 기록한다.
후자는 false discovery rate이며 TN을 쓰는 false positive rate와 구분한다. score 0·class 0/11 영역에 예측 면적의 50% 초과가 겹치면 평가에서 제외한다.
5장 지표는 전체 val mAP 또는 공식 VisDrone 평가를 대신하지 않는다. 오탐 감소나 품질 향상은 실제 학습 후 수치로 판단한다.

로컬 검증: 순수 함수 테스트, 실제 가중치 strict load, CPU 2개 샘플 loss/backward, 실제 가중치·VisDrone 데이터로 1 step 및 5쌍 비교 이미지 생성.
GPU 수렴·학습 시간·메모리·다중 rank 재개·EKS/사이드카 업로드는 미검증이다. 수정 코드는 Session 생성 뒤 모델 초기화와 baseline 추론을 하므로 이 단계의 예외도 FAILED progress에 기록된다.
