# detector-eval: 사전학습 YOLO는 이미 포크와 가위를 찾을 수 있을까?

Microsoft AI School 비전 수업에서 사진 40장으로 Azure Custom Vision을 써서 **포크·가위 전용 모델을 학습**했어요. 그런데 "포크"와 "가위"는 YOLO가 이미 학습한 COCO 80개 물체에 들어 있어요. 그래서 이런 질문이 생겨요. **추가 학습 없이 그냥 YOLO를 쓰면, 같은 40장에서 얼마나 잘 찾을까?**

이 저장소가 그걸 측정해요. 객체 탐지 지표(IoU, 매칭, COCO Average Precision)는 **NumPy로 직접 구현**했고, 공식 구현인 `pycocotools`와 결과를 대조해서 검증했어요.

[English README](README.md)

## 결과

| 모델 | 포크 AP50 | 가위 AP50 | mAP50:95 | 이미지 1장당 CPU 시간 |
|---|---|---|---|---|
| YOLO26n (최신, nano) | **0.44** | 1.00 | 0.56 | 35ms |
| **YOLO26s** (small) | **1.00** | **1.00** | **0.74** | 73ms |
| YOLO26m (medium) | 0.94 | 1.00 | 0.73 | 194ms |
| YOLO11n (이전 세대, nano) | 0.94 | 1.00 | 0.74 | 37ms |

*AP50: 정답 박스와 절반 이상 겹치면(IoU ≥ 0.5) 맞은 것으로 쳐요. 1.0이 만점이에요. mAP50:95는 0.95까지 더 엄격한 기준들의 평균이라서 박스를 얼마나 딱 맞게 그렸는지도 반영해요. 시간은 Windows 노트북 CPU(AMD)에서 이미지 크기 640으로 잰 중앙값이에요.*

![모델별 AP](figures/01_ap_by_model.png)

1. **이 두 물체는 추가 학습이 필요 없었어요.** YOLO26s는 기본 신뢰도 기준(0.25)에서 40개를 모두 찾았어요. 하나 더 찾은 박스는 `scissors_1` 가장자리에 있는 **진짜 가위**인데, 데이터에 라벨이 없는 물체예요(아래 설명).
2. **최신 nano 모델에는 사각지대가 있어요. 포크를 칫솔이라고 불러요.** YOLO26n은 포크 20개 중 15개에서 가장 확신하는 답이 틀렸어요. *칫솔(toothbrush)*이 9번, *비행기(airplane)*가 6번이에요. 그래서 기본 기준에서는 포크를 6개만 찾아요. 같은 속도인 이전 세대 YOLO11n은 19개를 찾아요.
3. **큰 모델이 더 좋지 않았어요.** YOLO26m은 YOLO26s보다 2.7배 느린데 성능은 조금 낮아요. 포크 4개를 신뢰도 0.25 이상의 *가위*로도 판단했고, 그중 하나는 0.68이에요.
4. **가위는 모든 모델에게 쉬웠어요.** 4개 모델 모두 AP50이 1.00이에요.

![속도와 정확도](figures/02_speed_vs_accuracy.png)

![YOLO26n이 포크를 부른 이름](figures/03_misnamed_forks.png)

## 0.74의 한계는 모델이 아니라 라벨 때문이에요

어떤 모델도 mAP50:95 0.74를 넘지 못해요. 아래 그림을 보면 이유가 보여요. **사람이 그린 라벨(초록)이 물체보다 일관되게 조금 커요.** 모델의 박스(빨강)는 그 안쪽에 들어가 있어요.

![겹침이 가장 낮은 물체](figures/04_lowest_overlap.png)

- 중앙값 기준으로 YOLO26s 박스의 **100%**가 라벨 안에 있어요. 라벨 면적은 포크에서 **10%**, 가위에서 8% 더 커요.
- 모델끼리는 라벨보다 **서로 훨씬 더 잘 맞아요.** YOLO26s와 YOLO11n 박스끼리의 IoU 중앙값은 **0.98**이지만, YOLO26s와 라벨 사이는 **0.905**예요.
- 포크가 더 손해를 봐요. 가늘고 가로로 놓인 포크가 많아서, 같은 몇 픽셀의 여백도 얇은 박스에서는 비중이 커요. `fork_16`, `fork_20`에서는 IoU가 0.59까지 떨어져요.

또 두 이미지(`scissors_1`, `scissors_10`)에는 왼쪽 끝에 잘려 보이는 **라벨 없는 가위가 하나 더** 있어요. 모델이 이걸 찾으면 틀린 것으로 채점돼요. 이렇게 작은 평가 데이터에서는 **라벨 품질이 순위의 최상단을 결정**해요.

## 동작 원리

**IoU** ([`boxes.py`](src/deteval/boxes.py)): 겹친 넓이 ÷ 합친 넓이예요. NumPy 브로드캐스팅으로 모든 박스 쌍을 한 번에 계산해요. Custom Vision 라벨은 비율 단위 `[left, top, width, height]`라서 먼저 픽셀 좌표로 바꿔요.

**Average Precision** ([`metrics.py`](src/deteval/metrics.py)), COCO 방식:
1. 한 클래스의 모든 탐지 결과를 이미지와 상관없이 신뢰도 순으로 정렬해요.
2. 위에서부터 차례로, 아직 짝이 없는 같은 클래스 라벨과 IoU가 기준 이상이면 정답(TP)으로 처리해요. 라벨 하나는 한 번만 짝지을 수 있어서, 같은 물체에 박스가 두 개면 하나는 오답(FP)이에요.
3. 탐지 하나를 처리할 때마다 정밀도와 재현율을 기록해요. 정밀도를 오른쪽부터 감소하지 않게 정리한 뒤, 재현율 101개 지점에서 값을 뽑아 평균해요.

**pycocotools로 검증했어요.** 무작위로 만든 박스에서 제 AP50과 AP50:95가 공식 `COCOeval`과 10⁻⁹ 이내로 같아요([`test_deteval.py`](tests/test_deteval.py)). 손으로 계산한 예제도 테스트해요. 예를 들어 같은 물체에 박스가 두 개면 하나가 FP가 되는지, IoU 기준이 0.3이냐 0.5냐에 따라 같은 박스의 판정이 바뀌는지 확인해요.

**모델은 한 번만 돌리고, 평가는 언제든.** [`scripts/run_yolo.py`](scripts/run_yolo.py)가 COCO 평가 설정(신뢰도 0.001 이상, 이미지당 최대 100개)으로 각 모델을 돌려서 모든 박스를 `data/detections/*.json`에 저장해요. 나머지는 전부 이 파일만 읽어요. 그래서 평가와 CI에는 PyTorch, GPU, 모델 파일이 필요 없어요. `figures/results.json`이 이 파일들로 계산한 값과 정확히 같은지도 테스트로 확인해요.

## 실행

```bash
git clone https://github.com/Dongjeen/detector-eval.git
cd detector-eval
pip install -e ".[dev]"
pytest -q                          # 테스트 15개: IoU, 손계산 AP, pycocotools 비교, 재현성
python -m deteval.experiments      # 모든 그래프와 figures/results.json을 다시 생성
```

모델을 직접 다시 돌리려면 (YOLO 모델 파일 총 약 70MB를 내려받아요):

```bash
pip install -e ".[detect]"
python scripts/run_yolo.py
```

## 한계

- **쉬운 사진 40장이에요.** 모두 단색 배경에 물체 하나만 있어요. 이 결과는 *이 환경에서 이 두 COCO 물체*라면 사전학습 YOLO로 충분하다는 뜻이에요. COCO에 없는 물체, 복잡한 배경, 특이한 각도처럼 커스텀 학습이 제값을 하는 경우는 따로 있어요.
- **Custom Vision 모델과는 직접 비교하지 않았어요.** 수업에서 바로 이 40장으로 학습했기 때문에, 같은 사진으로 채점하면 정확도가 아니라 암기를 재는 셈이에요.
- **시간 측정은 CPU 한 대 기준이에요** (Windows 11, AMD, 한 장씩, 모델 추론 시간만).

## 데이터와 라이선스

- 이미지: Microsoft [Azure-Samples/cognitive-services-sample-data-files](https://github.com/Azure-Samples/cognitive-services-sample-data-files) (MIT). 박스: [Custom Vision 객체 탐지 빠른 시작](https://learn.microsoft.com/azure/ai-services/custom-vision-service/quickstarts/object-detection). 자세한 내용은 [`data/NOTICE.md`](data/NOTICE.md)에 있어요.
- 모델: [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26, YOLO11 (AGPL-3.0). 모델 파일은 실행할 때 내려받고 이 저장소에는 넣지 않았어요. 저장소에는 모델이 출력한 박스만 들어 있어요.
