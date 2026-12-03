# Changes - KLUE YNAT 뉴스 제목 분류 프로젝트

## 1. 직접 구현 및 수정한 부분

### 데이터 전처리 및 분할

- 빈 제목과 중복 데이터 처리
- 학습 데이터와 평가 데이터 사이의 중복 제목 확인 및 정리
- 공식 Train 데이터를 학습/검증 데이터로 8:2 분할
- `random_state=42`, `stratify=label`을 적용해 분할 재현성 확보
- 공식 Validation 데이터를 최종 Test 용도로 사용

### 어휘 사전 구축

- 프로젝트에서 `tokenize` 함수를 구현하여 뉴스 제목 토큰화
- 학습 데이터만 사용해 토큰 빈도 계산
- 최소 등장 빈도 2, 최대 어휘 크기 30,000 설정
- `PAD`, `UNK` 특수 토큰 적용
- `vocab.json` 저장 및 불러오기 구현
- Validation 데이터의 OOV 비율 확인

### 모델 구현 및 개선

- 다수 클래스 기준선(DummyClassifier) 구현
- Word TF-IDF 기반 Logistic Regression 구현
- Character TF-IDF 특징 추가
- Word와 Character 특징을 결합한 모델 구현
- 클래스 가중치, n-gram 범위, 최대 특징 수, Logistic Regression의 C 값
  비교
- 최종 모델 H 저장 및 불러오기 구현
- 새로운 뉴스 제목을 입력받아 분야를 예측하는 함수 구현

### 평가 및 결과 분석

- Accuracy와 Macro-F1로 모델 성능 평가
- 모델별 실험 결과 비교표 생성
- 혼동 행렬 생성 및 CSV 저장
- 오분류 데이터 추출 및 10개 사례 분석용 CSV 생성
- 직접 작성한 새로운 뉴스 제목 5개 예측 및 CSV 저장

## 2. 주요 실험 변경 사항

- Word TF-IDF만 사용한 모델 B와 Word + Character TF-IDF 모델 C의 성능
  비교
- 문자 단위 n-gram을 추가해 단어 사전에 없는 표현 및 형태 패턴도
  특징으로 활용
- n-gram 범위와 최대 특징 수를 변경하며 성능 비교
- 클래스 가중치 적용 여부 비교
- Logistic Regression의 C 값을 비교하고 최종 모델 H의 설정 선택

## 3. 외부 자료 및 라이브러리 활용

### 데이터 출처

- KLUE 데이터셋: https://huggingface.co/datasets/klue/klue
- Hugging Face `datasets` 라이브러리의
  `load_dataset("klue/klue", "ynat")`를 이용해 데이터를 불러옴

### 사용 라이브러리

- pandas, NumPy: 데이터 처리
- scikit-learn: 데이터 분할, TF-IDF, Logistic Regression, 평가 지표
- SciPy: 희소 행렬 결합
- Matplotlib / Seaborn: 결과 시각화
- joblib: 모델 저장 및 불러오기

현재 확인된 프로젝트 설명 기준으로 외부 프로젝트의 전체 소스 코드를
그대로 가져와 사용한 사실은 확인되지 않았습니다. 외부 코드 조각을 추가로
참고했다면 해당 URL과 참고한 부분을 여기에 반드시 기록합니다.

## 4. 생성형 AI 활용 내역

- 코드 작성 및 오류 해결 과정에서 생성형 AI를 보조 도구로 활용
- TF-IDF, Character n-gram, Logistic Regression 개념과 적용 방법 확인
- 실험 결과 및 오분류 원인 분석 방향 검토
- README 및 프로젝트 문서 구성 보조

AI가 제안한 코드는 프로젝트 코드와 실행 결과를 확인한 후 필요한 부분을
반영했습니다. 최종 코드와 결과에 대한 검토 및 책임은 프로젝트 팀에
있습니다.
