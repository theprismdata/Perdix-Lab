# 이름 예측 실험 기록

이름 편집 코드와 패치는 제거했습니다. 기본 모델은 입력 임베딩과 출력층 가중치를 공유합니다.

- base0.json부터 base3.json까지는 편집 전 질문과 출력 토큰 ID입니다.
- ablation.json은 28층 FFN에서 일부 뉴런을 일시적으로 차단한 측정 결과입니다. probe.py와 ablate.py는 기본 모델을 읽고 측정합니다.
- answers.json과 controls.json은 과거 편집 실험의 결과입니다. 현재 모델에는 적용되지 않습니다.
