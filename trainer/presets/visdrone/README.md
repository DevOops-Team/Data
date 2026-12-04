# YOLO26n · VisDrone 프리셋 (GPU-337)

프론트 학습 이름에 `yolo`를 입력하면 `datasets/yolo26n-visdrone/v1/`의 모델·데이터·코드를 사용한다.
업로드 없이 다음 → 최종 확인 → 학습 시작을 누른다. EKS 생성과 실제 GPU 학습 검증은 별도이며 아직 수행하지 않았다.
Data trainer 이미지에 ultralytics 8.4.226과 checkpoint_artifacts 지원이 포함된 버전을 먼저 배포하고 Backend·Frontend를 반영해야 한다.

- 원본: [Ultralytics VisDrone](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/VisDrone.yaml), train 6,471장 / val 548장, 10개 클래스.
- 가중치: [공식 YOLO26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt).
- COCO 사전학습 가중치의 호환 층을 전이하고, 10클래스 출력 층은 seed 42로 초기화한다. 전체 모델은 2,538,260 params. 무작위 초기화 전체 학습과 구분한다.
- 기본값: full DDP / GPU 1개 / 640px / batch 4 / 20 epochs / AdamW lr 1e-4 / weight decay 5e-4 / cosine / warmup 0. UI에서 epochs·batch·lr·GPU 수를 조정할 수 있다.
- JSONL은 이미지·박스·무시 영역 인덱스이며 원본 JPEG는 두 ZIP에서 읽는다. 기존 플랫폼 `text-jsonl`은 전송 컨테이너 식별자로 유지하고, 전용 train.py가 탐지 데이터를 읽는다.
- train/val 파일명이 겹치면 패키징 실패. val 전체는 학습 입력으로 사용하지 않는다.

## 패키징과 게시

로컬 Python 환경에 trainer 이미지와 같은 버전의 torch·ultralytics·safetensors가 필요하다.
원본 train/val ZIP과 yolo26n.pt를 downloads 디렉터리에 둔다.

```sh
python prepare.py --downloads /path/downloads --output /path/v1
python publish.py --root /path/v1 --bucket devoops-prod-ckpt-947027666399-us-east-2 --profile devoops
```

SHA256·크기·원본 장수를 검증한다. 각 객체를 S3에 올린 뒤 크기·SHA256 메타데이터를 확인하고 manifest를 마지막에 조건부 생성한다.
이미 게시한 버전은 덮어쓰지 않는다. 코드나 데이터가 바뀌면 새 버전과 Backend named_datasets의 version을 함께 반영한다.

## 전후 비교

학습 전에 val을 객체 수·파일명으로 정렬하고 0/25/50/75/100% 지점의 5장을 선택한다. 개선된 결과만 골라 재선택하지 않는다.
현재 5장의 객체 수는 1 / 39 / 65 / 93 / 317이다.
학습 전은 COCO 전이 후 10클래스 헤드를 초기화한 동일 모델이고, 학습 후는 마지막 optimizer step을 반영한 모델이다.
따라서 학습 전 결과를 공식 COCO 80클래스 모델의 성능으로 해석하지 않는다.

마지막 체크포인트에 `yolo-before-01.jpg`~`05.jpg`, `yolo-after-01.jpg`~`05.jpg`,
`yolo-before-metrics.json`, `yolo-after-metrics.json`, `yolo-comparison.json`을 `.done`보다 먼저 저장한다.
프론트 완료 화면에서 이미지 5쌍을 표시하고 모든 파일을 내려받을 수 있다. 체크포인트 승인·펜싱·재개는 기존 Session/fit 프로토콜을 따른다.

평가는 confidence 0.25 / class-aware IoU 0.5의 일대일 매칭으로 TP·FP·FN·recall과 FP/(TP+FP)를 기록한다.
후자는 false discovery rate이며 TN을 쓰는 false positive rate와 구분한다. score 0·class 0/11 영역에 예측 면적의 50% 초과가 겹치면 평가에서 제외한다.
5장 지표는 전체 val mAP 또는 공식 VisDrone 평가를 대신하지 않는다. 오탐 감소나 품질 향상은 실제 학습 후 수치로 판단한다.

로컬 검증: 순수 함수 테스트, 실제 가중치 strict load, CPU 2개 샘플 loss/backward, 5장 추론.
GPU 수렴·학습 시간·메모리·다중 rank 재개·EKS/사이드카 업로드는 미검증이다.
