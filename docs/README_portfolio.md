# 포트폴리오 통합 실행 안내

> 탐색적 분석 완료: 사용자가 제작·기획 오리지널만 포함하도록 범위를 확정했다. [탐색적 결과](portfolio_integration/exploratory_2026-09-06/RESULTS.md)는 5편×3개국의 15건을 사용하며, 현재 제목과 시점 미확인 문화적 거리를 대리값으로 쓴 별도 분석이다. 기존의 엄격한 검증 데이터와 최종 연구 결과로 취급하지 않는다. 정책은 [research_policy.json](portfolio_integration/research_policy.json)에 저장했다.

탐색적 분석 재실행: `python explore_netflix.py --output portfolio_integration/exploratory_next` (기존 출력 폴더 덮어쓰기 금지). 캐시된 고정 버전 다국어 모델을 오프라인으로 사용한다. 국가·작품 랜덤절편과 유사도×거리 상호작용을 유지하되, 주모형의 통제변수·연도효과는 제외한다. 연도효과 및 고정효과 사전분포 표준편차 1·4의 민감도 분석을 별도 저장한다.

> 2026-09-06 추가: [1차 공식 출처 검증 결과](portfolio_integration/VERIFICATION_PROGRESS.md)를 별도 JSON 파생본으로 저장했다. 34편의 작품 자격·공개일 근거를 확보하고, 그중 5편×93개국의 첫 주 진입 여부 465건을 산출했다. 기존 검토 CSV와 아래 최초 통합 집계는 그대로 보존했다. 최종 회귀분석은 아직 완료되지 않았다.

포트폴리오 폴더의 기존 연구 자료를 aiagentproject의 새 첫 주차 패널 코드에 연결했다. 원본 자료는 그대로 유지하고, 파생 입력·검토표는 portfolio_integration 폴더에 저장했다. 데이터, 문화적 거리 계산, Python 모형과 R 모형을 같은 입력 정의로 실행할 수 있다.

## 현재 통합 결과

| 항목 | 확인 결과 |
| --- | --- |
| 원본 주간 차트 | 439,660행, 2021-07-04~2026-01-04 |
| TV 차트 | 219,830행, 94개국 |
| 기존 결과·smoke 파일 합계 | 6,265행 |
| 중복 관측을 제거한 기존 결과 | 2,675행, TMDB 시리즈 76개 |
| 국가×작품 검토표 | 76×94=7,144행 |
| 시즌 표기 | 82종, 비표준 표기 4종은 대응 확인 필요 |
| 국가별 현지 제목 후보 | 802개, 검증 완료 표시는 하지 않음 |
| 홉스테드 거리 | 70개국 계산, 20개국 매칭 없음, 4개 해외지역 대리값 기본 제외 |
| 기존 거리 재현 검증 | 기존 정책으로 73개 수치 비교, 최대 오차 약 8.9e-16 |

7,144행은 검토 대상이며 최종 분석 표본이 아니다. 기존 파일은 차트에 등장한 작품에서 만들어졌기 때문에 미진입 작품까지 포함한 전체 모집단의 완전성을 보장하지 않는다. 예능·다큐·애니메이션 후보도 포함되어 있어 한국 드라마/Netflix Original 자격 확인이 필요하다. 현재 이관된 76개 후보 중 새 출처 검증 계약을 충족한 작품은 0개로 기록했다.

## 바로 열어볼 파일

- portfolio_integration/data/master_review.csv: 작품 자격과 Netflix 공개일을 검토할 마스터
- portfolio_integration/data/country_controls_review.csv: 계산한 문화적 거리와 국가별 이용자 수 입력 칸
- portfolio_integration/data/local_titles_review.csv: 같은 국가의 TMDB 현지 제목 후보
- portfolio_integration/review/review_panel.csv: 국가×작품 검토표
- portfolio_integration/review/title_issues.csv: 영어 제목 대체/언어별 대체/제목 충돌 검토
- portfolio_integration/review/season_inventory.csv: 시즌 및 비표준 표기 대응 검토
- portfolio_integration/review/snapshot_differences.csv: 기존 결과 파일 간 값의 차이
- portfolio_integration/source_manifest.json: 원본 파일 경로, 역할, SHA-256, 접근 상태
- portfolio_integration/config.json: 분석 입력 경로와 기간 설정

원본 보고서 두 버전과 과제 안내는 source_manifest의 reference_document로 연결했다. 보고서의 과거 결과를 새 설계에서 재추정된 결과로 옮기지 않았다. AI Nuance in Translation.pptx는 OneDrive 온라인 전용이라 내용 확인이 불가능했고 상태를 onedrive_online_only로 기록했다. OneDrive에서 해당 파일을 로컬에 내려받아야 내용 통합이 가능하다.

## 실행 순서

프로젝트 루트 aiagentproject에서 실행한다. 포트폴리오 폴더의 통합연구_실행.ps1도 같은 코드로 연결된다.

~~~powershell
# 이미 만들어진 통합 결과와 현재 검증 완료 작품 수 확인
python integrate_portfolio.py status

# 검토 후 패널 생성. 먼저 다운로드 없이 구조만 확인하려면:
python integrate_portfolio.py analyze --skip-similarity

# 실제 제목 임베딩을 계산하면서 패널 생성
python integrate_portfolio.py analyze

# 필수 통제변수까지 보완한 후 Python 베이지안 혼합모형
python integrate_portfolio.py analyze --fit-model

# 별도의 R 최대우도 혼합모형 (R/lme4가 있는 환경)
Rscript h2_cultural_distance.R portfolio_integration/results/research_panel.csv portfolio_integration/results/r_model

# 나중에 원본이 갱신되면 새 폴더에 통합한다. 기존 검토 파일은 보존한다.
python integrate_portfolio.py prepare --output portfolio_integration_v2
~~~

prepare는 이미 존재하는 출력 폴더를 덮어쓰지 않는다. 통합본의 검토 칸에 작성한 내용을 보존하기 위한 동작이다. 기존 폴더의 검토 파일을 수정한 뒤 analyze로 분석을 진행한다. 새로운 모집단 후보를 API로 수집하려면 기존 k_netflix_originals.py --collect-master도 그대로 사용할 수 있으며 work_id를 맞춰 검토 마스터에 추가한다.

## 무엇을 보완해야 분석되는가

1. master_review.csv에서 is_netflix_original, is_korean_drama, eligibility_source를 확인한다. TMDB에 Netflix 네트워크가 있다는 사실이나 GPT의 Original/Adaptation 분류만으로 확정하지 않는다.
2. netflix_release_date와 release_date_source에 실제 Netflix 공개일·근거를 입력한다. tmdb_release_date는 기존 방영일 후보로 보존했으며 검증 날짜로 복사하지 않았다. Weak Hero 등 비표준 시즌 표기/배급 시점 차이는 별도 확인한다.
3. 분석 국가에서 동일 날짜에 공개했음을 확인했다면 availability_scope=global을 기입한다. 국가별 차이가 있으면 availability_review.csv에 제공 여부·공개일·근거를 입력한다.
4. aliases_review.csv와 season_inventory.csv를 확인한 후 마스터의 chart_mapping_verified=1과 chart_mapping_source를 기록한다. 기본 분석은 시리즈 최초 공개/시즌 1이다. 후속 시즌을 분석하려면 해당 시즌의 별도 마스터·공개일을 작성한다. Class/Part/New Blood를 임의 시즌 번호로 바꾸지 않는다.
5. local_titles_review.csv의 후보를 실제 국가별 Netflix 제목과 대조하고 verified=1 및 근거를 보완한다. 충돌 후보와 영어 제목 대체값은 title_issues.csv에서 따로 확인한다.
6. country_controls_review.csv에 국가별 이용자 수와 측정 기준일·출처를 입력한다. 홉스테드 거리 값은 채워 두었지만 원자료 기준일이 확인되지 않아 cultural_distance_as_of는 비워 두었다. 파일 작성일을 측정 기준일로 간주하지 않는다.
7. work_controls_review.csv에 시리즈/프랜차이즈 여부 및 공개 전 배우·감독 인지도와 측정 기준일·출처를 입력한다.

자세한 컬럼 정의는 README_k_netflix.md에 있다. 제외할 작품은 마스터에서 자격 플래그를 0으로 지정하면 감사 기록에 남는다. 미확인 값은 빈칸으로 유지한다. 검증된 작품이 없으면 analyze는 오류로 중단하며, 첫 주 성과가 전부 0인 가짜 분석 결과를 만들지 않는다.

## 문화적 거리 코드 통합

기존 build_cultural_distance.py의 한국 기준 6차원, 전체 홉스테드 국가 분산(ddof=1), 국가명 별칭을 재사용했다. 확장자는 CSV지만 실제 내용이 XLSX인 Hofstedes Dimensions Data.csv를 파일 형식으로 판별해 읽는다. 한국 기준 차원의 누락, 중복 국가명, 0/결측 분산은 오류로 처리하고 일부 차원만으로 평균을 계산하지 않는다.

기존의 France 대리값(GP/MQ/RE/NC)은 기본 제외하고 hof_match에 남긴다. 기존 정책을 그대로 재현하려면 prepare에 --allow-territory-proxy를 지정한다. 기존 거리 검증은 이 옵션을 켠 동일 조건에서 수행하므로 계산법의 변화와 대리값 정책 차이를 분리해 확인할 수 있다. 원래 산출물은 93개국이고 새 원본 목록에는 KR이 추가된다. hof_estim은 원자료 값을 그대로 보존하며 민감도 분석에서 참고한다.

## 보고서와 R 코드 연결

기존 보고서는 2023–2024년 Top5, 직역/의역 이진 분류, 관측 빈도로 나눈 국가 A/B, 일부 버전의 구체성 변수를 사용한다. 기존 h2_cultural_distance.R도 is_top5, Trans_Type_Code 및 Final_Analysis_Data.csv를 기대했다. 해당 분석 파일은 제공된 폴더에 없다.

통합 R 코드는 새 research_panel.csv의 first_week_top10, title_similarity_score, cultural_distance를 사용한다. 국가와 TMDB 시리즈의 교차 랜덤절편, 유사도×거리, 공개연도 및 통제변수를 사용한다. 검증된 제목과 완전 관측 행만 선택하고 결측 제외 수·표준화 기준·수렴·특이 적합 여부를 기록한다. 통제변수가 없다고 자동으로 모델에서 빠지지 않으며 상수 변수만 별도 기록 후 제외한다.

R 결과는 lme4의 최대우도/Laplace 적합과 Wald 구간이다. Python의 변분 베이즈 사후분포 구간과 수치를 동일하게 해석해서는 안 된다. 기존 문서의 의역 효과 가설 판정·p값은 새 설계의 결과로 재사용하지 않는다. [lme4 공식 모형 설명](https://lme4.github.io/lme4/reference/glmer.html)

현재 Python 통합·회귀 테스트는 실행했지만 Rscript가 PATH에 없어 R 실행 검증은 생략되었다. 실제 연구 데이터의 모형 적합은 검토 입력 보완 이후에 가능하다.
