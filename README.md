# 사전학습 체스 트랜스포머는 체스를 얼마나 이해하는가

DeepMind가 공개한 **ChessBench 9M 행동가치(action-value) 트랜스포머**를 고정해 두고, 층마다 무엇이 담겨 있는지를 프로브(probe)로 들여다본 데이터마이닝 텀 프로젝트입니다. 사람이 체스 퍼즐을 푸는 순서를 따라 세 가지를 확인합니다.

| 실험 | 질문 |
|---|---|
| ① 상황 판단 | 모델은 어떤 칸이 공격받는지 알고 있는가 |
| ② 전술 판별 | 핀, 포크, 희생 같은 전술 정보가 표현 안에 있는가, 그리고 꺼낼 수 있는가 |
| ③ 수 결정 | 탐색 없이 한 번에 판단하는 모델은 어디까지 풀고 어디서 막히는가 |

마지막으로 두 모델(수 결정 모델 + 전술 판별 모델)을 붙여, 퍼즐을 풀며 조언을 받는 명령줄 도구를 만들었습니다.

## 노트북 구성

| 노트북 | 실험 | 내용 | 주요 결과 파일 (`results/`) |
|---|---|---|---|
| `00_setup.ipynb` | ③ | 9M 체크포인트와 Lichess 퍼즐 DB 받기, 퍼즐 10만 개 추리기, 첫 정답률과 남은 수별 실패율, Stockfish로 사례 검증 | `data/puzzles_100k.parquet`, `data/steps_9M.parquet` |
| `01_features.ipynb` | ① | 층별(0~8) 은닉 상태 추출(학습된 모델 + 무작위 모델), 칸 프로브: 기물 종류, 상대가 공격하는 칸 | `features/positions.parquet`, `features/probe_results_day1.csv` |
| `02_attack_and_tactics.ipynb` | ①② | 내가 공격하는 칸, 거울 라벨 비교, 전술 테마 15개 프로브, 블록별 이득, 출구 비교 | `day2_*.csv`, `day2_*.png` |
| `03_tactic_matched.ipynb` | ②③ | 짝을 맞춘 전술 프로브(핀·포크·걸린 기물), 같은 짝의 정답률, 전체 전술 행동 비교, 희생 분리, 사례 분석 | `day4_*.csv`, `day4_*.png` |
| `04_step_probes.ipynb` | ③ | 정답 수열을 따라 단계별 전술 신호와 정답률, 남은 수로 다시 묶기, 위치 임베딩 분석 | `day5_*.csv`, `day5_*.png` |
| `05_tactic_model.ipynb` | ② | 전술 판별 모델: 임베딩·블록 1~7 고정, 블록 8부터 처음부터 학습. 정밀도·재현율, 헷갈림 분석, 판 위 확인 | `day8_*.csv`, `day8_*.png`, `features/tactic_model_head.pkl` |
| `06_advisor_cli.ipynb` | ②③ | 두 모델을 얼린 번들로 묶고, Lichess 퍼즐과 나란히 쓰는 조언자 명령줄 | `models/advisor_bundle_v1.pkl`, `day9_advisor_log_*.csv` |

## 주요 결과

- **① 상대가 공격하는 칸**은 1층부터 또렷하게 읽힙니다. 선형 프로브 최고 PR-AUC 0.956(6층), MLP 0.994(5층), 무작위 모델 + MLP 최고 0.722. 같은 형식의 라벨로 조건을 맞춰 비교하면 **상대의 공격이 내 공격보다 더 선명하게** 담겨 있습니다.
- **② 관계가 복잡한 전술일수록 깊은 블록에서 쌓입니다.** 프로브 점수가 오른 폭 중 블록 2~7에서 오른 비율이 걸린 기물 0.27, 핀·굴절 0.75, 희생 0.84, 유인 0.85입니다. 원래 모델의 7층 표현 위에 블록 하나를 새로 학습한 전술 판별 모델은 15개 테마에서 평균 ROC-AUC 0.933을 냈습니다.
- **③ 끝까지 남은 수가 깊을수록 실패합니다.** 남은 수 1~5에서 실패율 0.9%, 6.9%, 11.9%, 20.0%, 19.7%(`00` 10절). 첫 수를 틀린 퍼즐도 다음 수 정답률은 맞힌 퍼즐과 같아서(0.888 대 0.889, `04`), 실패는 특정한 한 수에서 일어납니다.

자세한 해석과 한계는 보고서를 참고해 주세요.

## 실행 방법

### 환경
- Google Colab, GPU 런타임(T4로 확인, L4·A100 권장)
- 각 노트북 첫 셀이 [google-deepmind/searchless_chess](https://github.com/google-deepmind/searchless_chess)를 받고 필요한 패키지를 설치합니다. 주요 패키지: `jax`, `dm-haiku`, `orbax-checkpoint`, `optax`, `chess`, `pandas`, `scikit-learn`, `torch`(01~04번 프로브)

### 드라이브 폴더
모든 노트북은 구글 드라이브의 `MyDrive/chess_probe/` 아래를 씁니다. 첫 실행 때 자동으로 만들어져요.

```
chess_probe/
├── checkpoints/9M/      # 00번이 받는 9M 체크포인트
├── data/                # 퍼즐 DB, puzzles_100k.parquet
├── features/            # 국면 표, 학습한 가중치
├── results/             # 결과 표(csv)와 그림(png)
└── models/              # 06번의 얼린 번들
```

### 실행 순서
`00 → 01 → 02 → 03 → 04 → 05 → 06` 순서로 실행해요. 뒤 노트북이 앞 노트북의 결과 파일을 읽습니다.

| 노트북 | 먼저 있어야 하는 것 |
|---|---|
| 01 | 00번의 체크포인트와 `puzzles_100k.parquet` |
| 02, 03, 04 | 01번의 `positions.parquet`. 층별 특징은 Colab 로컬 디스크(`/content/feats`, 모델당 약 15GB)에 있어서 세션이 바뀌면 각 노트북의 추출 셀이 다시 만듭니다 |
| 05 | 00번의 퍼즐 10만 개, 02번의 `day2_theme_probes.csv`(테마 목록) |
| 06 | 05번의 `tactic_model_head.pkl`과 7절 기준값(`day8_tactic_model_precision_recall.csv`). 번들이 없을 때 한 번 만들고, 그 뒤로는 번들만 불러와요 |

### 06번 조언자 사용법
한쪽에 Lichess 퍼즐을 열고, 마지막 셀의 명령줄에 수를 입력해요.

```
> puzzle Vz2yS      퍼즐 불러오기 (10만 개에 없으면 Lichess API에서)
> Nd3+              내 수 입력. 정답대로 두면 상대 응수는 자동으로 들어가요
> undo · answer · fen <FEN> [수] · show · help · q
```

수 결정 모델은 승률 상위 4수와 "1위가 2위보다 나을 확률"을, 전술 판별 모델은 기준값을 넘는 테마를 보여 줍니다. 0.85 이상이면 `[확신]`으로 표시해요(보정은 확인하지 않음). 퍼즐마다 전술 판별 모델의 학습·개발·검증 세트 중 어디에 속하는지도 표시해요.

## 재현성
- 퍼즐 표본, 분할, 프로브 학습은 모두 시드를 고정했어요. 01~04번은 대국 단위 80/20, 05번은 대국 단위 70/10/20 분할입니다.
- 모든 정답률과 프로브 점수는 학습에 쓰지 않은 검증 세트에서 잰 값이에요. 05번은 멈출 시점을 개발 세트로만 정했어요.

## 한계
- 프로브는 관찰 도구라서, 표현과 행동의 연결은 상관이지 인과가 아닙니다.
- 01~04번의 국면 벡터는 모델이 고른 최선 수를 함께 넣은 입력에서 뽑았어요.
- 시드 하나로 학습했고, Lichess 테마 라벨은 서로 겹칩니다.
- 전술 판별 모델은 퍼즐 국면(상대의 실수 직후)으로만 학습했어요.

## 데이터와 모델
- 모델: [google-deepmind/searchless_chess](https://github.com/google-deepmind/searchless_chess) 9M 행동가치 체크포인트
- 퍼즐: [Lichess 퍼즐 데이터베이스](https://database.lichess.org/#puzzles)
- 체크포인트, 퍼즐 데이터, 추출한 특징과 학습한 가중치는 용량 때문에 저장소에 넣지 않았어요. 노트북을 실행하면 다시 받거나 만듭니다.

## 참고문헌
- Ruoss, A. et al. (2024). Amortized Planning with Large-Scale Transformers: A Case Study on Chess. NeurIPS 2024.
- Schultz, J. et al. (2025). Mastering Board Games by External and Internal Planning with Language Models. ICML 2025.

## AI 사용
실험 설계 논의, 노트북 코드 작성, 결과 검증에 Claude(Anthropic)를 썼고, 실험 범위 논의에 Gemini(Google)를 참고했어요. 코드는 직접 리뷰하며 수정했고, 보고서는 직접 작성했습니다. 자세한 내역은 보고서의 AI 사용 내역과 부록을 참고해 주세요.

---
202045811 민정환 · 데이터마이닝 텀 프로젝트 (2026년 2학기)
