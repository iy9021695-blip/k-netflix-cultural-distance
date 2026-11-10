# data — 원본 데이터 받는 곳

원본 데이터는 재배포 조건이 명확하지 않아 저장소에 넣지 않았습니다. 아래에서 직접 받아 한 폴더(이하 `<source>`)에 모은 뒤 `integrate_portfolio.py --source <source>`로 실행합니다.

| 파일명 (`<source>/` 아래) | 내용 | 받는 곳 |
|---|---|---|
| `2026-01-07_global_weekly.xlsx` | 넷플릭스 국가별 주간 Top10 (2021-07-04 ~ 2026-01-04) | [Netflix Top 10](https://www.netflix.com/tudum/top10) 사이트의 데이터 다운로드 |
| `Hofstedes Dimensions Data.csv` | 홉스테드 6차원 국가 점수 | [The Culture Factor (Hofstede)](https://www.theculturefactor.com/) 등에서 공개한 dimension data matrix |
| `k_originals_full.csv`, `k_originals_final_with_korean_title.csv` | 원래 연구에서 TMDB로 수집한 작품 목록과 결과 | `legacy/k_netflix_originals.py`로 다시 수집 (TMDB API 키 필요) |

파생 데이터(`portfolio_integration/data/` 아래 차트 정리본, 국가 목록, 검토표 등)는 위 원본에서 다음 명령으로 다시 만들 수 있습니다. 기존 출력 폴더는 덮어쓰지 않으므로 새 폴더 이름을 지정하세요.

```powershell
python integrate_portfolio.py prepare --source <source> --output portfolio_integration_new
```

이 저장소에 포함된 데이터는 `portfolio_integration/data/master_review.csv`(작품 후보 76편의 TMDB 메타데이터와 검토 칸) 하나입니다. 테스트가 이 파일을 사용합니다.
