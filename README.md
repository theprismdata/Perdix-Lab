# Perdix-Lab

**Built with GLM-Edge**

Perdix-Lab은 GLM-Edge 1.5B Chat의 연산 구조를 PyTorch로 직접 구현하고, 질문에 따라 모델 내부 신호와 출력이 어떻게 달라지는지 조사하는 실험 프로젝트입니다. 추론에는 공개된 [GLM-Edge 1.5B Chat](https://huggingface.co/zai-org/glm-edge-1.5b-chat)의 가중치를 사용합니다.

| 항목 | 구성 |
| --- | --- |
| 모델 크기 | 1,472,055,296개 파라미터 · BF16 · 입력 임베딩과 출력 가중치 공유 |
| 디코더 | 28층 · 은닉 차원 2,048 · FFN 중간 차원 6,144 |
| 어텐션 | GQA · 쿼리 헤드 16개 · 키와 값 헤드 각각 4개 |
| 토크나이저 | 어휘 59,264개 · 최대 문맥 8,192토큰 |

## 시작하기

Python 3.12와 [uv](https://docs.astral.sh/uv/)를 사용하는 예시입니다. 가중치 파일은 약 3.19GB이며, 저장소에는 포함하지 않습니다.

```sh
git clone https://github.com/theprismdata/Perdix-Lab.git
cd Perdix-Lab/glm-edge
uv venv --python 3.12
uv pip install -r requirements.txt
curl -fL --retry 3 -o model/model.safetensors https://huggingface.co/zai-org/glm-edge-1.5b-chat/resolve/main/model.safetensors
.venv/bin/python glm_edge.py '너의 이름이 뭐야' --max-new-tokens 72
```

기본 추론은 CPU에서 실행합니다. [모델 구현](glm-edge/glm_edge.py)과 [구조도](glm-edge/architecture.svg)에서 입력 토큰부터 다음 토큰 예측까지의 계산을 확인할 수 있습니다.

## 실험

- **객관식 평가** — [100문항](glm-edge/test_data/samples.jsonl)의 보기를 순환해 네 번 측정했습니다. 복원 모델과 Transformers 원본 구현은 MPS에서 400회 모두 같은 선택지를 골랐습니다. [정답률은 36.25%](glm-edge/test_data/report.md)였고 A를 345번 선택했습니다. 이 수치는 해당 문항과 프롬프트에서 관측한 결과입니다.
- **코드 생성** — [생성 과제](glm-edge/coding_eval.py)와 [실행 결과](glm-edge/test_data/coding/results.json)를 제공합니다. 생성 코드를 실행하기 전에는 내용을 직접 검토하세요.
- **신경망 추적** — [추적 코드](glm-edge/name_trace/trace.py)는 각 층의 마지막 위치에서 벡터 변화량과 어텐션 분포를 기록합니다. [뉴런 차단 실험](glm-edge/identity/)에서는 마지막 층의 특정 뉴런을 일시적으로 차단했을 때 이름 예측이 어떻게 달라지는지 확인합니다.

[실행 및 평가 안내](glm-edge/README.md)에서 실험별 명령을 확인할 수 있습니다.

## 라이선스

프로젝트 코드는 [Apache License 2.0](LICENSE)을 따릅니다. GLM-Edge 모델 관련 자료의 이용 조건은 [GLM-Edge License](glm-edge/model/LICENSE)를 확인하세요.
