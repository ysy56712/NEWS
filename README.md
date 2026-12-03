# KLUE YNAT 뉴스 제목 분야 분류 프로젝트

## 1. 프로젝트 소개

KLUE YNAT 데이터셋을 이용해 뉴스 제목을 7개 분야로 분류하는 자연어처리
프로젝트입니다. 뉴스 제목의 단어 단위 특징(Word TF-IDF)과 문자 단위
특징(Character TF-IDF)을 추출하고, 두 특징을 결합한 Logistic Regression
모델로 분야를 예측합니다.

**분류 분야:** IT과학, 경제, 사회, 생활문화, 세계, 스포츠, 정치

## 2. 데이터셋

- 데이터셋: [KLUE (Hugging
  Face)](https://huggingface.co/datasets/klue/klue)
- 설정(config): `ynat`
- 데이터 불러오기: `load_dataset("klue/klue", "ynat")`
- 입력: 뉴스 제목(`title`)
- 정답 레이블: 7개 뉴스 분야(`label`)

노트북에서 `datasets` 라이브러리로 데이터셋을 내려받습니다. 원본 데이터
전체는 저장소에 업로드하지 않습니다.

### 데이터 분할

| 구분                               | 데이터 수 | 용도                        |
|------------------------------------|----------:|-----------------------------|
| 공식 Train                         |    45,678 | 학습 및 검증 분할의 원본    |
| 최종 Train                         |    36,542 | 모델 학습                   |
| Validation                         |     9,136 | 모델 및 하이퍼파라미터 선택 |
| 공식 Validation을 활용한 최종 Test |     9,107 | 최종 성능 평가              |

공식 Train 데이터를 `train_test_split`으로 8:2 분할했으며,
`random_state=42`, `stratify=label`을 적용했습니다. 공식 Validation
데이터는 프로젝트에서 최종 Test 용도로 사용했습니다.

## 3. 전처리 및 어휘 사전

- 빈 제목 및 중복 데이터 처리
- 프로젝트에서 구현한 `tokenize` 함수 사용
- 학습 데이터만으로 어휘 빈도 계산
- 최소 등장 빈도: 2
- 최대 어휘 크기 설정: 30,000
- 실제 어휘 크기: 24,045
- 특수 토큰: `PAD`, `UNK`
- Validation OOV 비율: 19.68%

어휘 사전은 노트북 실행 시 `news_project/vocab/vocab.json`에 저장됩니다.
TF-IDF Vectorizer의 `fit`도 학습 데이터에만 수행하고,
Validation/Test에는 `transform`만 적용합니다.

## 4. 모델 및 실험

### 비교 모델

| 모델 | 구성                                                         |
|------|--------------------------------------------------------------|
| A    | 다수 클래스 기준선(DummyClassifier)                          |
| B    | Word TF-IDF + Logistic Regression                            |
| C    | Word + Character TF-IDF + Logistic Regression                |
| D    | Word TF-IDF + Logistic Regression, `class_weight="balanced"` |
| H    | Word + Character TF-IDF + Logistic Regression, 개선 설정     |

### 최종 모델 H 설정

| 항목                     | 설정                     |
|--------------------------|--------------------------|
| Word tokenizer           | 프로젝트 `tokenize` 함수 |
| Word n-gram              | (1, 1)                   |
| Word `min_df`            | 2                        |
| Word `max_features`      | 30,000                   |
| Character n-gram         | (2, 5)                   |
| Character `min_df`       | 2                        |
| Character `max_features` | 30,000                   |
| TF-IDF                   | `sublinear_tf=True`      |
| 분류기                   | Logistic Regression      |
| `C`                      | 2.0                      |
| `max_iter`               | 1,000                    |
| `solver`                 | `lbfgs`                  |
| Seed                     | 42                       |

Word/Character 특징을 결합해 학습합니다. n-gram 범위, 최대 특징 수,
클래스 가중치, Logistic Regression의 C 값을 바꾸는 실험도 수행했습니다.

## 5. 실험 결과

### Validation 비교 결과

| 모델                       | Accuracy | Macro-F1 |
|----------------------------|---------:|---------:|
| A: 다수 클래스 기준선      |   0.1821 |   0.0440 |
| B: Word TF-IDF             |   0.8007 |   0.7852 |
| C: Word + Character TF-IDF |   0.8456 |   0.8319 |

### 최종 모델 H의 Test 결과

| 지표     |   결과 |
|----------|-------:|
| Accuracy | 0.7927 |
| Macro-F1 | 0.7916 |

위 수치는 기존 노트북 실행 기록을 기준으로 작성했습니다. 재실행 환경이나
라이브러리 버전에 따라 소수점 결과가 달라질 수 있으므로, 제출 전 최신
실행 결과와 일치하는지 확인하세요.

## 6. 생성되는 결과 파일

노트북을 처음부터 순서대로 실행하면 아래 파일이 `news_project/` 아래에
생성됩니다.

``` text
news_project/
├── data/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── vocab/
│   └── vocab.json
├── models/
│   └── final_model.joblib
└── results/
    ├── experiment_results.csv
    ├── final_test_results.csv
    ├── confusion_matrix_H.csv
    ├── error_analysis_H.csv
    ├── error_analysis_10.csv
    └── new_predictions_H.csv
```

- `experiment_results.csv`: 실험별 Validation 성능 비교
- `final_test_results.csv`: 최종 Test 성능
- `confusion_matrix_H.csv`: 최종 모델 혼동 행렬
- `error_analysis_H.csv`: 전체 오분류 사례
- `error_analysis_10.csv`: 오분류 사례 10개와 분석 메모
- `new_predictions_H.csv`: 직접 작성한 뉴스 제목 5개 예측 결과

`final_model.joblib`은 재생성을 위해 노트북에서 저장하지만, 대용량 모델
업로드를 피하기 위해 GitHub에는 올리지 않습니다. `data/`의 데이터 CSV도
재생성 가능한 산출물이므로 저장소에 업로드하지 않는 것을 권장합니다.

## 7. 설치 및 실행 방법

### 실행 환경

- Python 3.10 이상 권장
- Jupyter Notebook 또는 Google Colab

### 로컬 실행

저장소를 내려받은 뒤 프로젝트 폴더에서 실행합니다.

``` bash
python -m venv .venv
```

Windows:

``` bash
.venv\Scripts\activate
```

macOS/Linux:

``` bash
source .venv/bin/activate
```

필요한 라이브러리를 설치합니다.

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jupyter를 실행합니다.

``` bash
jupyter notebook
```

`notebooks/` 폴더의 노트북을 열고 첫 번째 셀부터 마지막 셀까지 순서대로
실행합니다. 첫 실행 시 Hugging Face에서 KLUE 데이터셋을 내려받으므로
인터넷 연결이 필요합니다.

### Google Colab 실행

1.  GitHub에서 노트북을 내려받거나 Colab에서 GitHub 노트북을 엽니다.
2.  런타임을 연결합니다.
3.  첫 번째 셀부터 순서대로 실행합니다.
4.  실행이 끝나면 `news_project/` 폴더에서 결과 파일을 확인합니다.

## 8. 저장소 구성 예시

실제 GitHub에 업로드한 경로에 맞춰 파일명과 폴더명을 유지하세요.

``` text
KLUE-YNAT-News-Classification/
├── README.md
├── requirements.txt
├── config.py
├── changes.md
├── notebooks/
│   └── Untitled16 (7).ipynb
└── results/
    ├── experiment_results.csv
    ├── final_test_results.csv
    ├── confusion_matrix_H.csv
    ├── error_analysis_10.csv
    └── new_predictions_H.csv
```

`vocab.json`은 노트북 실행 후 `news_project/vocab/vocab.json`에
생성됩니다. 제출 시 별도 `vocab.json`을 저장소 최상위에 둘 경우 실제
위치를 이 문서와 일치시켜 주세요.

## 9. GitHub 업로드 시 유의사항

- 원본 데이터 전체와 `news_project/data/`는 업로드하지 않습니다.
- `final_model.joblib` 등 대용량 모델 파일은 업로드하지 않습니다.
- `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, 캐시 파일은
  제외합니다.
- `requirements.txt`, `config.py`, 노트북, `vocab.json`, 결과 CSV는 과제
  제출 기준에 맞춰 포함합니다.
- 비공개 저장소라면 담당 교수님에게 열람 권한을 부여합니다.

## 10. 재현성 및 분석 시 주의사항

- 데이터 분할과 Logistic Regression에 `random_state=42`를 사용합니다.
- 모델 설정 선택은 Validation 결과를 기준으로 하고, 최종 Test 결과를
  확인한 뒤 설정을 다시 조정하지 않습니다.
- `error_analysis_10.csv`의 원인 설명은 추출된 각 뉴스 제목, 실제
  레이블, 예측 레이블을 직접 대조해 검토한 후 제출하세요.
- 새로운 뉴스 제목 5개의 예측 분야는 노트북의 `new_predictions_H.csv`
  실행 결과를 기준으로 보고서와 README에 반영하세요.
