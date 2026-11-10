# 포트폴리오 통합 자료

원본: <source>/

국가별 TV 차트 219,830행, 94개국, 기존 작품 76개의 후보를 연결했습니다.

review/review_panel.csv는 7,144행의 검토 표이며 연구 결과가 아닙니다. 첫 주차 종속변수는 자격·공개일·제공 여부 검토 전이므로 결측입니다.

data/*_review.csv를 검토·보완한 뒤 프로젝트 루트에서 다음을 실행하세요:

    python integrate_portfolio.py analyze --output "portfolio_integration"

세부 입력 정의와 원본 보고서/R 분석의 변경점은 ../README_portfolio.md와 ../README_k_netflix.md를 참고하세요. 원본 파일은 source_manifest.json에 출처와 해시로 연결했습니다.
