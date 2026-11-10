"""Read-only schema/format inspection for the supplied research portfolio."""
from pathlib import Path
import json
import sys
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd


def inspect(root, skip=()):
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        if path.name in skip:
            continue
        if getattr(path.stat(), 'st_file_attributes', 0) & 0x400000:
            print(json.dumps({'file': path.name, 'status': 'onedrive_online_only'}, ensure_ascii=False))
            continue
        try:
            with path.open('rb') as stream:
                signature = stream.read(8)
        except OSError as exc:
            print(json.dumps({'file': path.name, 'read_error': str(exc)}, ensure_ascii=False))
            continue
        result = {'file': path.name, 'bytes': path.stat().st_size,
                  'signature': signature.hex()}
        if path.suffix.lower() in ('.csv', '.xlsx'):
            try:
                if zipfile.is_zipfile(path):
                    with pd.ExcelFile(path, engine='openpyxl') as workbook:
                        result['sheets'] = workbook.sheet_names
                        data = pd.read_excel(workbook, keep_default_na=False)
                else:
                    data = pd.read_csv(path, keep_default_na=False)
                result.update(rows=len(data), columns=list(data.columns))
                fields = [c for c in ['country_iso2','country_name','week','category','show_title',
                          'season_title','tmdb_id','tmdb_release_date','original_based',
                          'tmdb_local_title_source','country','cd_kogut_singh','estim'] if c in data]
                result['sample'] = data[fields].head(3).to_dict('records')
                for field in ['country_iso2','tmdb_id','show_title']:
                    if field in data:
                        result[field+'_unique'] = int(data[field].nunique())
                for field in ['category','tmdb_local_title_source']:
                    if field in data:
                        result[field+'_counts'] = data[field].value_counts().to_dict()
                if 'week' in data:
                    weeks = pd.to_datetime(data.week, errors='coerce')
                    result['week_minmax'] = [str(weeks.min()), str(weeks.max())]
            except Exception as exc:
                result['read_error'] = str(exc)
        elif path.suffix.lower() == '.docx':
            with zipfile.ZipFile(path) as archive:
                doc = ET.fromstring(archive.read('word/document.xml'))
                ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                paragraphs = [''.join(p.itertext()) for p in doc.findall('.//w:p', ns)]
                selected = [p for p in paragraphs if any(term in p for term in
                            ('3.1', '종속 변수', '독립 변수', '통제 변수', '2023~2024',
                             '2023년부터', '2022', '333개', '49개', '4.4', '가설 4'))]
                result['method_excerpts'] = [p[:700] for p in selected[:12]]
        elif path.suffix.lower() == '.pptx':
            result['is_zip'] = zipfile.is_zipfile(path)
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    inspect(Path(sys.argv[1]), sys.argv[2:])
