# GLM-Edge 1.5B Chat

![GLM-Edge 모델 전체 구조와 디코더 블록](architecture.svg)

이 폴더에서 직접 구현한 PyTorch 모델만 실행합니다. 모델 가중치와 토크나이저는 zai-org/glm-edge-1.5b-chat에서 가져왔습니다. 이용 조건은 [모델 라이선스](model/LICENSE)를 확인하세요.

```sh
.venv/bin/python glm_edge.py '1+1은 얼마야?' --max-new-tokens 16
```

환경을 새로 만들 때는 Python 3.12로 `uv venv --python 3.12` 후 `uv pip install -r requirements.txt`를 실행합니다. 기본 모델 경로는 이 폴더의 model/입니다. 가중치 파일 model/model.safetensors는 Git 추적에서 제외됩니다.

단일 질문에 대해 매 단계 전체 문맥을 계산하고 가장 높은 점수의 토큰을 선택합니다. 입력과 응답을 합쳐 8,192토큰 이내로 사용하세요.

## 복원 모델 평가

[test_data/samples.jsonl](test_data/samples.jsonl)에 직접 작성한 4지선다 100문항이 있습니다. 각 줄의 answer는 options 순서에 대응하는 A~D입니다. 아래 명령은 glm-edge 폴더에서 실행합니다.

```sh
.venv/bin/python -m unittest test_eval
.venv/bin/python test_eval.py --device mps
for i in 1 2 3; do .venv/bin/python test_eval.py --device mps --shift "$i"; done
```

첫 명령은 데이터 형식과 분포만 검사합니다. 두 번째는 기본 순서로 추론하고, 마지막은 보기를 왼쪽으로 한 칸씩 더 순환해 정답 위치를 바꿉니다. CPU 실행 시 mps를 cpu로 바꾸세요. 결과는 test_data/results-장치-이동칸수.jsonl에 덮어씁니다.

각 문항에서 첫 출력 위치의 A~D 로짓 중 가장 높은 값을 고릅니다. first_token은 전체 어휘에서 가장 높은 토큰이며 first_correct는 그 토큰 자체가 정답인지 나타냅니다. 자유 서술이나 풀이 과정은 평가하지 않습니다. [실행 결과와 오답](test_data/report.md)

네 번 실행한 뒤 `.venv/bin/python test_data/report.py mps > test_data/report.md`로 보고서를 갱신합니다.

## 내부 신호 추적

[저장소 첫 화면의 설치 안내](../README.md)에 따라 가중치를 먼저 준비하세요. 실험 코드는 기본 모델과 같은 파일 구성을 가진 `model-tunning-1/`을 참조합니다. 새로 복제한 저장소에서만 다음 명령으로 기본 모델 폴더를 연결합니다. 기존 실험용 폴더가 있으면 그대로 사용합니다.

```sh
test -e model-tunning-1 || ln -s model model-tunning-1
PYTHONPATH=. .venv/bin/python name_trace/trace.py
```

질문과 생성 토큰별 기록은 `name_trace/trace.json`에 저장합니다. 이 파일은 Git 추적에서 제외됩니다. Apple Silicon의 MPS 환경에서는 아래 명령으로 [이름 예측 실험](identity/README.md)을 다시 실행할 수 있습니다. 실행 시 기존 측정 결과 파일을 갱신합니다.

```sh
PYTHONPATH=. .venv/bin/python identity/probe.py
PYTHONPATH=. .venv/bin/python identity/ablate.py
```
