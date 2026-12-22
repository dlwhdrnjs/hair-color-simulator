"""rules.json, products.json 을 고친 뒤 실행하면 index.html 을 파일로 열 때 쓰는 내장 사본도 갱신됩니다."""
import json, pathlib
d = pathlib.Path(__file__).parent
data = {n: json.loads((d / f'{n}.json').read_text('utf-8')) for n in ('rules', 'products')}
(d / 'advisor-data.js').write_text('// 자동 생성: update-fallback.py\nconst ADVISOR_DATA = ' + json.dumps(data, ensure_ascii=False) + ';\n', 'utf-8')
print('advisor-data.js 갱신')
