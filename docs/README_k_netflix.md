# 한국 Netflix Original 드라마 연구 파이프라인

두 개선안에 맞춰 2022–2025년 작품 모집단에서 국가×작품 행을 먼저 만들고, 국가별 공개 첫 주 Top10 진입 여부를 생성한다. 원본 코드는 k_netflix_originals_legacy.py.bak에 보존했다.

기존 포트폴리오의 실제 차트·수집 결과·홉스테드 자료를 연결한 실행법은 [README_portfolio.md](README_portfolio.md)에 있다. 통합 입력은 portfolio_integration/config.json으로 관리하며, build_cultural_distance.py로 기존 6차원 거리 계산을 재현할 수 있다.

## 빠른 실행

Python 3.10 이상에서 사용한다. 현재 검증 환경은 Python 3.12이다. 프로젝트의 기존 venv는 다른 Python 버전일 수 있으므로 설치와 실행에 같은 인터프리터를 사용한다.

~~~powershell
python -m pip install -r requirements-k-netflix.txt

# API 키와 모델 다운로드 없이 가상 자료로 전체 ETL 확인
python k_netflix_originals.py --master examples/k_netflix/master.csv --input examples/k_netflix/charts.csv --country-controls examples/k_netflix/country_controls.csv --work-controls examples/k_netflix/work_controls.csv --local-titles examples/k_netflix/local_titles.csv --skip-similarity --output examples/k_netflix/demo_panel.xlsx

# 테스트 (외부 API와 임베딩 호출은 모의 응답, 혼합모형은 실제 합성 데이터 적합)
python -m unittest discover -s tests -v
~~~

예제의 작품·ID·이용자 수·문화적 거리·인지도·출처는 모두 가상이다. 예제 결과는 3작품×3국가=9행이며, 첫 주 진입 2행, 미진입 4행, 차트 불완전/누락 3행이다. 작은 예제는 모형 추정용이 아니다.

## 실제 자료 준비와 실행

~~~powershell
# 환경변수에 본인의 키를 설정한 뒤 후보 작품 수집
$env:TMDB_API_KEY = "YOUR_TMDB_KEY"
python k_netflix_originals.py --collect-master --unit series --output candidates.xlsx

# 네이버 뉴스 검색 근거도 함께 수집하려면
$env:NAVER_CLIENT_ID = "YOUR_NAVER_CLIENT_ID"
$env:NAVER_CLIENT_SECRET = "YOUR_NAVER_CLIENT_SECRET"
python k_netflix_originals.py --collect-master --naver-evidence --output candidates_with_evidence.xlsx

# 검토·보완한 마스터와 국가별 Top10 원자료로 패널 생성
python k_netflix_originals.py --master reviewed_master.xlsx --input country_weekly.xlsx --aliases title_aliases.csv --country-controls country_controls.csv --work-controls work_controls.csv --local-titles reviewed_local_titles.csv --output research_panel.xlsx

# 선택: 현지 제목 후보 수집 / GPT 보조 점수 / 통계 모형 적합
# 위 패널 생성 명령에 필요한 옵션을 추가한다.
# --enrich-tmdb
# --gpt-assist --gpt-model gpt-4o-mini
# --fit-model
~~~

TMDB·네이버·GPT 호출은 각 옵션을 켰을 때만 수행한다. GPT는 OPENAI_API_KEY가 필요하고 키가 없으면 결측과 missing_api_key 상태를 남긴다. 임베딩은 유효한 제목 쌍이 있을 때만 로드하며 첫 실행에는 모델 다운로드가 발생할 수 있다. --skip-similarity로 생략할 수 있다.

--collect-master는 검토할 후보를 만든다. 수집 이후 is_netflix_original, is_korean_drama, netflix_release_date 및 근거 필드를 검토·기입해야 패널의 연구 표본으로 포함된다. 이 API 검색만으로 Netflix Original 전체 목록의 완전성을 보장할 수 없으므로 공식 발표/카탈로그와 대조해 누락 후보도 마스터에 추가해야 한다. 원자료·검토된 모집단이 제공되지 않은 상태에서 실제 연구 결과를 생성하지 않는다.

## 분석 단위와 첫 주차

기본 --unit series는 2022–2025년에 최초 공개한 시리즈의 시즌 1을 후보로 수집한다. 이전에 시작한 시리즈의 후속 시즌까지 포함하려면 --collect-master --unit season을 사용한다. 이 경우 각 시즌의 공개일로 기간을 필터링한다. 수동 마스터에서는 work_id 하나가 정확히 하나의 tmdb_id/season_number 조합이어야 한다.

기간 필터는 검증된 마스터의 Netflix 최초/시즌 공개일에 적용한다. 국가별 공개일이 다르면 --availability에서 덮어쓴다. 국가별 지연 공개가 2026년이면 그 실제 공개 주를 관측하며, 필요하면 분석 단계에서 공개연도로 추가 제한한다.

첫 주차는 공개일이 포함된 월요일~일요일이다. 금요일 공개는 3일, 일요일 공개는 1일의 노출 기회를 가지며 exposure_days로 저장하고 모형 기본 통제변수에 포함한다. 공개 후 연속 7일이나 최초 Top10 진입 주와 다른 정의다. 2025-12-31 공개작에는 2026-01-04에 종료되는 차트가 필요하므로 차트 날짜를 2025-12-31에서 잘라내지 않는다. [넷플릭스의 주간·시즌 집계 설명](https://about.netflix.com/en/news/top-10-things-about-netflix-top-10)

국가 목록은 한국 작품의 진입 국가와 무관하게 원본 국가별 TV 차트 전체에서 추출한다. KR도 기본 포함하며 ID(인도네시아), NA(나미비아)도 보존한다. 차트가 전혀 없는 국가를 행에 추가하거나 사전 정의한 국가 목록을 쓰려면 --countries를 지정한다. 세계 모든 국가에서 Top10을 제공한다는 가정은 하지 않는다.

| first_week_top10 | 조건 |
| --- | --- |
| 1 | 공개·제공 여부가 확인되고 공개 주에 정확히 대응하는 Top10 기록이 있음 |
| 0 | 공개·제공 확인, 해당 국가·주 순위 1~10 모두 수집, 제목 대응 검토 완료, 진입 기록 없음 |
| 결측 | 비공개, 공개일/제공 여부 미확인, 차트 불완전·누락, 제목 대응 미검토·모호함 |

마스터의 미진입 작품도 패널에 남는다. 단, 연구 표본 자격 자체가 미확인인 후보는 제외하고 master_audit에 사유를 남긴다. 국가/주 차트 10개 순위가 없는 자료로 미진입 0을 만들 수 없다. 이미 한국 작품만 걸러놓은 데이터가 아닌 전체 국가별 원본 파일을 제공해야 한다.

first_observed_top10_week와 ever_top10_observed는 공급된 차트 안에서의 보조 관측 정보다. ever_top10_observed=0은 전 기간에 한 번도 진입하지 않았다는 증거가 아니다. 종속변수로 사용하지 않는다.

## 입력 계약

CSV/TSV/XLSX/XLS를 읽는다. XLS는 별도 xlrd 설치가 필요하다. 날짜는 YYYY-MM-DD, 국가 코드는 두 글자 ISO 코드, 이항 플래그는 0/1/빈칸이다. 출처에는 검토 가능한 URL 또는 문헌·내부 자료 식별자를 기록한다. 코드가 출처 문자열의 진위를 인증하지는 않는다.

### 1. --master: 독립적으로 구축한 모집단

필수 컬럼:

| 컬럼 | 내용 |
| --- | --- |
| work_id | 변하지 않는 작품/시즌 키 |
| tmdb_id, season_number | 양의 정수, 조합 중복 불가 |
| tmdb_english_title, tmdb_ko_name | TMDB 영어명과 한국어 원제 |
| netflix_release_date | 검증된 Netflix 공개일, TMDB 방영일 자동 대체 금지 |
| is_netflix_original | Netflix Original 자격 1/0/결측 |
| is_korean_drama | 한국 드라마 자격 1/0/결측; 영화·예능·다큐 등 제외 |
| eligibility_source | 두 자격 판단의 근거, 복수 출처는 세미콜론 등으로 기록 |
| release_date_source | Netflix 공개일 근거 |
| availability_scope | global / country / 빈칸 |
| chart_mapping_verified | 차트 제목/시즌 대응을 검토했으면 1 |
| chart_mapping_source | 대응 검토의 출처/기록 |

global은 분석 국가들에서 같은 날 공개했음을 검증했을 때만 기입한다. country 또는 빈칸이면 해당 국가의 --availability 정보가 필요하다.

Netflix Original 여부와 각본의 원작 유무는 다른 변수다. 웹툰 각색작도 Netflix Original일 수 있다. original_based와 original_based_source 같은 선택 컬럼을 추가해 보존할 수 있지만 GPT가 사실로 자동 분류하지 않는다. 배우/감독 이름과 TMDB 현재 인기도 스냅샷은 후보 자료에 저장하며 과거 공개 전 인지도 변수로 자동 투입하지 않는다.

### 2. --input: 국가별 원본 주간 차트

필수: country_iso2, week, category, weekly_rank, show_title.
선택: season_title. week는 일요일 종료일, weekly_rank는 1~10 정수이다. category=TV만 사용하며 Films는 제외한다. 국가 정보가 없는 글로벌 차트는 오류로 중단한다.

제목은 유니코드를 보존하여 정규화하되 시즌 번호를 제거하지 않는다. 같은 이름의 다른 작품이나 시즌을 임의로 합치지 않는다. 기본 매칭은 "Title: Season N", "Season N"을 인식하고, 시즌명이 비어 있거나 show_title과 같으면 해당 제목의 단일 시즌 1만 자동 대응한다. "Limited Series", "Part 1" 등은 --aliases에 실제 원자료 표기를 등록한다. 하나의 시즌이 여러 파트로 출시되면 첫 공개 주만 관측한다. 파트를 별도 연구 단위로 쓰려면 추가 설계가 필요하다.

### 3. 선택적 차트·공개·제목 파일

| 옵션 | 컬럼 |
| --- | --- |
| --aliases | work_id, show_title, season_title, source |
| --countries | country_iso2 |
| --availability | work_id, country_iso2, available, country_release_date, source |
| --local-titles | work_id, country_iso2, local_title, verified, source |

availability의 국가 행은 global 설정보다 우선한다. available=1이면 국가 공개일이 필수다. available=0은 미진입 0 대신 결측이다.

현지 제목은 동일 국가의 TMDB data.name/대체제목에서 수집한다. 서로 다른 후보가 있으면 모호함으로 남기고, 다른 나라의 같은 언어 제목이나 영어 제목을 자동 대입하지 않는다. --local-titles에 입력한 제목이 우선하며 verified=1은 사람이 실제 현지 제목을 검토했다는 뜻이다. [TMDB 번역 API](https://developer.themoviedb.org/reference/tv-series-translations)

### 4. --country-controls: 국가×연도 통제변수

필수 키는 country_iso2, year이다. 다음 두 변수 각각 값, 출처, 측정 기준일 컬럼이 필요하다.

- netflix_users, netflix_users_source, netflix_users_as_of
- cultural_distance, cultural_distance_source, cultural_distance_as_of
- 추가 필수: cultural_distance_method

year는 적용할 국가별 공개연도다. netflix_users는 이용자/가입자/가구 중 하나로 정의를 사전 통일하고 source에 자료 정의를 남긴다. 없는 국가 수치를 다른 연도나 지역 합계로 채우지 않는다. 모형에는 log1p(netflix_users)를 사용한다.

cultural_distance는 한국을 기준으로 연구자가 선택한 이론·차원·계산법에 따라 산출한 연속값을 입력한다. 문화적 거리가 정해지지 않은 상태에서 임의 수치나 상·하위 국가 더미로 대체하지 않는다. cultural_distance_method에는 이론, 사용 차원, 기준국, 표준화 모집단/분산 방식 등을 명시한다. 이 스크립트는 선택되지 않은 이론을 자동 결정하지 않고 입력된 거리와 출처를 연결한다.

### 5. --work-controls: 작품 통제변수

필수 키는 work_id이다. 각 변수에 값, 출처, 측정 기준일이 필요하다.

- is_series, is_series_source, is_series_as_of
- actor_recognition, actor_recognition_source, actor_recognition_as_of
- director_recognition, director_recognition_source, director_recognition_as_of

is_series는 연구상 정의한 기존 시리즈/프랜차이즈 연계 여부(0/1)다. 모든 표본이 TV 시리즈라는 매체 분류와 구분해야 한다. season_number>1만을 후속 시즌 여부로 쓰려면 그 정의를 명시한 외부 통제변수 파일을 만든다. 추후 시즌이 생겼다는 현재 정보를 과거 첫 시즌 공개 시점의 상태에 소급하지 않는다.

인지도는 비음수의 일관된 척도로 제공한다. 주연 범위, 감독 식별, 검색량/과거 출연작 등 측정법을 출처에 명시한다. 네이버 검색 결과 개수를 인지도로 자동 바꾸지 않는다.

모든 통제변수는 *_as_of가 국가 공개일 이하여야 분석값으로 연결한다. 기준일·출처가 없거나 공개 후 자료이면 원래 값은 *_reported에 보존하고 분석값은 결측으로 둔다. *_as_of는 파일을 내려받은 날이 아니라 측정값의 기준일이다.

## 의미 유사도와 GPT 보조

주 독립변수 title_similarity_score는 다국어 문장 임베딩의 cosine 유사도이며 범위는 [-1, 1]이다. 제목 누락 시 결측이다. 같은 제목 쌍/문자열은 중복 인코딩하지 않는다. 기본 모델은 paraphrase-multilingual-MiniLM-L12-v2이고 --embedding-model 및 --embedding-revision으로 모델과 커밋을 고정할 수 있다. 고정하지 않은 revision은 metadata에 null로 남으므로 최종 연구에서는 모델 버전을 고정한다.

GPT 보조값 gpt_semantic_similarity는 별도 0~1 연속 평가다. 오류/불확실성/키 누락을 0.5로 대체하지 않는다. 이유와 모델 이름을 저장하고 표본 자격·각색 여부를 판단시키지 않는다. 직관성/구체성 점수와 직역·의역 분류는 분석 변수에서 제거했다. 두 척도의 범위가 다르므로 같은 척도로 간주하거나 단순 평균하지 않는다.

OpenAI Docs를 참고해 Responses API의 구조화된 JSON 응답을 사용하도록 바꿨다. GPT 점수는 연구자가 검토할 보조 측정이며 검증된 정답으로 취급하지 않는다. [OpenAI 공식 구조화 출력 문서](https://developers.openai.com/api/docs/guides/structured-outputs)

## 랜덤효과 모형

--fit-model은 다음 교차 랜덤절편 이항 로짓을 적합한다.

~~~text
logit(P(첫 주 Top10=1))
  = 절편 + 의미 유사도 + 문화적 거리 + 유사도×거리
    + 통제변수 + 공개연도 효과
    + 국가 랜덤절편 + 작품(TMDb 시리즈) 랜덤절편
~~~

시즌 단위 입력도 같은 TMDB 시리즈의 랜덤절편을 공유한다. 기본 통제변수는 log_netflix_users, is_series, actor_recognition, director_recognition, exposure_days다. --model-controls로 사전에 선택한 통제변수를 명시할 수 있다. 이 옵션 뒤에 값을 쓰지 않으면 통제변수 없는 탐색 모형이다.

검증된 현지 제목과 필요한 변수의 완전 관측 행만 사용하고 제외 행 수를 기록한다. 모형에서 연속 주효과와 통제변수를 표준화하고 그 유사도×거리 상호작용을 계산한다. 상수 통제변수는 제외 목록에 기록하며 핵심 변수의 무변이, 단일 종속변수 범주, 설계행렬 공선성, 부족한 표본은 오류로 중단한다. 고정효과 표준화 기준도 저장한다.

statsmodels의 베이지안 이항 혼합모형을 변분 베이즈로 적합한다. 출력 구간은 변분 사후분포의 정규근사 구간이며 빈도주의 신뢰구간/p값이 아니다. 사전분포, 수렴 여부, 사용 표본, 제외한 상수 변수, 계수와 분산을 저장한다. 비수렴이면 패널·오류 메타데이터만 보존하고 계수를 성공 결과로 내보내지 않는다. [statsmodels 공식 혼합모형 문서](https://www.statsmodels.org/stable/generated/statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM.html)

관측자료의 연관성을 추정하는 모형이다. 출시 시점, 제목 측정 신뢰도, 완전 사례 선택과 국가별 제공 여부에 따른 편향을 연구에서 별도 검토해야 한다.

## 검증 자료와 출력

.xlsx는 실제 Excel 통합문서로 저장하며 panel, master_audit, chart_coverage, unmatched_titles, first_week_wide 시트를 포함한다. 옵션에 따라 naver_evidence, model_fixed_effects, model_variance, model_sample을 추가한다. .csv/.tsv는 패널과 같은 이름 접두사의 보조 CSV로 저장한다. 실행 정보는 .metadata.json에 저장한다.

unmatched_titles에는 다른 나라 작품 등 연구 대상이 아닌 차트 제목도 포함된다. 모든 행이 오류라는 뜻은 아니다. 연구 대상작의 별칭 누락/모호함을 찾는 검토 자료로 사용한다.

네이버 뉴스 API는 기사 URL·제목·스니펫을 수집해 needs_review로 저장한다. 검색은 원작 여부·Original 자격의 검증 근거를 찾는 보조 수단이며 기사 내용을 확인한 후 마스터를 수정해야 한다. [네이버 뉴스 검색 공식 문서](https://developers.naver.com/docs/serviceapi/search/news/news.md)

성공 API 응답은 .cache/k_netflix에 요청 식별자 해시로 캐시한다. --refresh-cache로 갱신한다. 키는 환경변수에서 읽고 파일에 저장하지 않는다. 실제 API 접속은 모의 테스트와 별개로 본인의 키·네트워크에서 확인해야 한다.

구성 파일은 k_netflix_originals.py(입력·패널·출력), k_netflix_enrichment.py(API·제목·유사도), k_netflix_model.py(혼합모형)로 나누었다. 기존 process_top10 함수명은 유지하되 반환값은 최초 진입 목록에서 전체 첫 주 패널로 변경되었고, 외부에서 사용하던 직역/의역·GPT 원작 분류 함수는 제거되었다.
