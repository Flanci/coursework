from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import pandas as pd
import re
from collections import Counter, defaultdict
import io
import math
import csv
import numpy as np
import bz2

try:
    import pymorphy3 as pymorphy
except ImportError:
    import pymorphy2 as pymorphy

morph = pymorphy.MorphAnalyzer()
csv.field_size_limit(2147483647)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- СТОП-ЛИСТ ----------
STOP_WORDS = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне 
было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять 
уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто 
чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем 
чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через 
эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя 
такой им более всегда конечно всю между
нем нею ими нами вами оно её ею
трех тремя двух двумя одного одним одних
пошел прошел пришел ушел вышел вошел нашел взял дал стал мог идет идут шел шла
мое моя мои твой твоя твои свой своя свои наш наша наши ваш ваша ваши
вперед даёт дает дают дал дала дадим впереди
четко ясно точно эхо живет придется ведет свое ельцин ельцина""".split())

PROPER_NAMES = set("""ельцин ельцина путин путина медведев медведева навальный навального 
собянин собянина кадыров кадырова лавров лаврова шойгу 
горбачев горбачева ленин ленина сталин сталина хрущев хрущева брежнев брежнева 
андропов черненко романов николай александр владимир дмитрий сергей андрей 
иван петр павел михаил борис юрий олег игорь роман максим антон
черномырдин черномырдина гусинский гусинского березовский березовского
москва москвы россия россии украина украины европа европы америка сша 
германия франция китай япония лондон париж берлин пекин чечня чечни чеченец чеченцы""".split())

LOANWORDS = set("""менеджмент маркетинг брендинг стартап инновация коммуникация инвестиция 
презентация консалтинг логистика аутсорсинг аудит девелопер риелтор брокер дилер дистрибьютор 
мерчендайзинг промоушен спонсор тизер трейлер блокбастер ремейк сиквел приквел кастинг 
хайп лайк репост стрим контент блогер инфлюенсер коворкинг фрилансер аутсорсер 
дедлайн брейншторм митинг воркшоп кейс бэкграунд фидбэк чек-лист лайфхак 
ковид локдаун карантин вакцинация бустер ревакцинация""".split())

ARCHAISMS = set("""очи ланиты чело уста перст десница шуйца выя рамена 
отрок отроковица живот зерцало ветрило токмо аки паче дабы понеже зане""".split())


def is_borrowed(word: str) -> bool:
    if word in LOANWORDS:
        return True
    if len(word) > 6 and word.endswith(('инг', 'изм', 'ция', 'ость', 'мент')):
        return True
    return False


def get_word_type(word: str) -> str:
    if word in ARCHAISMS:
        return "архаизм"
    if is_borrowed(word):
        return "заимствование"
    return "нейтральное"


def fit_trend(series):
    xs, ys = [], []
    for i, v in enumerate(series):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    n = len(xs)
    if n < 3:
        return None
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    t_mean = xs.mean()
    sxx = float(((xs - t_mean) ** 2).sum())
    if sxx == 0:
        return None
    b = float(((xs - t_mean) * (ys - ys.mean())).sum() / sxx)
    a = float(ys.mean() - b * t_mean)
    resid = ys - (a + b * xs)
    dof = n - 2
    sigma = float(math.sqrt((resid ** 2).sum() / dof)) if dof > 0 else 0.0
    return {
        "rate": max(0.0, -b) * 100.0,
        "f0": math.exp(a),
        "sigma": sigma,
        "n": n,
        "t_mean": t_mean,
        "sxx": sxx,
        "slope": b,
        "intercept": a,
    }


def predict_range(fit, t0, conf=0.95):
    z = {0.90: 1.645, 0.95: 1.960, 0.99: 2.576}.get(conf, 1.96)
    y_hat = fit["intercept"] + fit["slope"] * t0
    se = fit["sigma"] * math.sqrt(1.0 + 1.0 / fit["n"] + (t0 - fit["t_mean"]) ** 2 / fit["sxx"])
    return math.exp(y_hat), math.exp(y_hat - z * se), math.exp(y_hat + z * se)


def is_name(word: str, low_n: int, up_n: int) -> bool:
    if word in PROPER_NAMES:
        return True
    total = low_n + up_n
    if total > 0 and (up_n / total) > 0.30:
        return True
    if up_n > low_n and low_n < 10:
        return True
    return False


CLEAN_RE = re.compile(r'[^а-яА-ЯёЁ\s]')
_LEMMA_CACHE = {}


def get_lemma(form: str):
    hit = _LEMMA_CACHE.get(form)
    if hit is not None:
        return hit
    try:
        p = morph.parse(form)[0]
        tag = p.tag
        result = (p.normal_form, tag.POS, ('NUMR' in tag), (tag.POS == 'NPRO'))
    except Exception:
        result = (form, None, False, False)
    _LEMMA_CACHE[form] = result
    return result


def parse_corpus(contents, filename, enc):
    forms_by_year = defaultdict(Counter)
    all_forms = Counter()
    form_case_count = defaultdict(lambda: [0, 0])

    for chunk in pd.read_csv(
        io.BytesIO(contents),
        chunksize=100000,
        on_bad_lines='skip',
        encoding=enc,
        encoding_errors='replace',
        engine='c',
        low_memory=False,
    ):
        text_col = None
        for col in ['text', 'content', 'body', 'article']:
            if col in chunk.columns:
                text_col = col
                break
        if not text_col:
            continue

        year_col = None
        for col in ['issue_year', 'year', 'date', 'published_at']:
            if col in chunk.columns:
                year_col = col
                break
        if not year_col:
            continue

        chunk = chunk.dropna(subset=[text_col, year_col])
        if chunk.empty:
            continue

        if year_col in ['date', 'published_at']:
            chunk['parsed_year'] = pd.to_datetime(chunk[year_col], errors='coerce').dt.year
        else:
            chunk['parsed_year'] = pd.to_numeric(chunk[year_col], errors='coerce')
        chunk = chunk.dropna(subset=['parsed_year'])
        if chunk.empty:
            continue
        chunk['parsed_year'] = chunk['parsed_year'].astype(int)

        cleaned = chunk[text_col].astype(str).str.replace(CLEAN_RE, ' ', regex=True)

        years_list = chunk['parsed_year'].tolist()
        texts_list = cleaned.tolist()

        for year, text in zip(years_list, texts_list):
            if year < 1900 or year > 2100:
                continue
            words = text.split()
            if not words:
                continue

            good_words = []
            for raw in words:
                if len(raw) < 3:
                    continue
                word = raw.lower()
                if word in STOP_WORDS:
                    continue

                is_cap = raw[0].isupper()
                if is_cap:
                    form_case_count[word][1] += 1
                else:
                    form_case_count[word][0] += 1

                good_words.append(word)

            if not good_words:
                continue
            c = Counter(good_words)
            forms_by_year[year].update(c)
            all_forms.update(c)

    MIN_COUNT = 5
    form_lemma = {}

    for form, cnt in all_forms.items():
        if cnt < MIN_COUNT:
            form_lemma[form] = None
            continue

        low_n, up_n = form_case_count[form]
        if is_name(form, low_n, up_n):
            form_lemma[form] = None
            continue

        lemma, pos, is_num, is_pron = get_lemma(form)
        if is_num or is_pron or lemma in STOP_WORDS or pos in ('PREP', 'CONJ', 'PRCL'):
            form_lemma[form] = None
        else:
            form_lemma[form] = lemma

    all_lemmas = Counter()
    lemmas_by_year = defaultdict(Counter)

    for year, counter in forms_by_year.items():
        agg = Counter()
        for form, cnt in counter.items():
            lemma = form_lemma.get(form)
            if lemma is None:
                if form_lemma.get(form, 'MISS') == 'MISS':
                    low_n, up_n = form_case_count[form]
                    if is_name(form, low_n, up_n):
                        continue
                    lemma2, pos, is_num, is_pron = get_lemma(form)
                    if is_num or is_pron or lemma2 in STOP_WORDS:
                        continue
                    lemma = lemma2
                else:
                    continue
            agg[lemma] += cnt
        lemmas_by_year[year] = agg
        all_lemmas.update(agg)

    lemma_case = defaultdict(lambda: [0, 0])
    for form, (low_n, up_n) in form_case_count.items():
        if form_lemma.get(form) is not None:
            lemma = form_lemma[form]
            lemma_case[lemma][0] += low_n
            lemma_case[lemma][1] += up_n

    return all_lemmas, lemmas_by_year, lemma_case


def check_quality(word_by_year, years, top_list, conf=0.95):
    if len(years) < 3:
        return None
    test_year = years[-1]
    train_years = years[:-1]

    errors, sq_errors = [], []
    hits, total = 0, 0

    for w in top_list:
        train_series = [word_by_year[y].get(w, 0) for y in train_years]
        fit = fit_trend(train_series)
        if not fit:
            continue
        t_test = len(train_years)
        point, lo, hi = predict_range(fit, t_test, conf)
        actual = word_by_year[test_year].get(w, 0)

        eps = 1e-9
        err = abs(math.log(point + eps) - math.log(actual + eps))
        errors.append(err)
        sq_errors.append(err ** 2)
        if lo - eps <= actual <= hi + eps:
            hits += 1
        total += 1

    if total == 0:
        return None

    return {
        "train_years": f"{years[0]}–{train_years[-1]}",
        "test_year": int(test_year),
        "n_words": total,
        "mae": float(np.mean(errors)),
        "rmse": float(math.sqrt(np.mean(sq_errors))),
        "coverage": hits / total,
        "conf": conf,
    }


@app.post("/process-file")
async def upload_file(file: UploadFile = File(...)):
    contents = await file.read()

    if file.filename.endswith('.bz2'):
        try:
            contents = bz2.decompress(contents)
        except Exception as e:
            return JSONResponse({"error": f"Ошибка распаковки .bz2: {str(e)}"}, status_code=400)

    enc = 'utf-8'
    if 'lenta' in file.filename.lower():
        try:
            contents[:100000].decode('cp1251')
            enc = 'cp1251'
        except UnicodeDecodeError:
            enc = 'utf-8'

    try:
        word_totals, word_by_year, lemma_case = parse_corpus(contents, file.filename, enc)
        if not word_totals:
            return JSONResponse({"error": "Не удалось найти текст или года. Проверьте колонки файла."}, status_code=400)

        years = sorted(word_by_year.keys())
        if len(years) < 3:
            return JSONResponse({"error": "В файле меньше 3 уникальных лет. Нужна история для прогноза."}, status_code=400)

        top_list = [w for w, c in word_totals.most_common(3000) if c >= 10]

        words = []
        for w in top_list:
            low_n, up_n = lemma_case[w]
            if is_name(w, low_n, up_n):
                continue

            series = [word_by_year[y].get(w, 0) for y in years]
            fit = fit_trend(series)
            if not fit:
                continue

            if fit["rate"] < 0.05:
                continue

            if word_totals[w] > 50000:
                continue

            point, lo, hi = predict_range(fit, len(years), 0.95)
            last_count = word_by_year[years[-1]].get(w, 0)

            if last_count < 2:
                continue

            p_passive = max(0.0, fit["rate"] / 100.0)

            words.append({
                "word": w,
                "type": get_word_type(w),
                "rate": round(fit["rate"], 2),
                "f0": round(fit["f0"], 1),
                "sigma": round(fit["sigma"], 4),
                "n": fit["n"],
                "p_passive_1y": round(p_passive, 4),
                "ci_1y": [round(lo, 2), round(hi, 2)],
            })

        validation = check_quality(word_by_year, years, top_list, conf=0.95)

        forecast_10y = None
        if words:
            w_total = 0
            p_total = 0
            lo_total = 0
            hi_total = 0
            for w in top_list:
                low_n, up_n = lemma_case[w]
                if is_name(w, low_n, up_n):
                    continue

                series = [word_by_year[y].get(w, 0) for y in years]
                fit = fit_trend(series)
                if not fit:
                    continue
                last_count = word_by_year[years[-1]].get(w, 0)
                if last_count < 2:
                    continue

                p1 = max(0.0, fit["rate"] / 100.0)
                p = min(0.999, 1.0 - math.pow(1.0 - p1, 10))

                w_total += last_count
                p_total += p * last_count
                lo_total += max(0.0, p - 0.05) * last_count
                hi_total += min(1.0, p + 0.05) * last_count

            if w_total > 0:
                forecast_10y = {
                    "p_passive": p_total / w_total,
                    "p_passive_lo": lo_total / w_total,
                    "p_passive_hi": hi_total / w_total,
                    "n_words": len(words)
                }

        return JSONResponse({
            "mode": "raw",
            "years": years,
            "words": words,
            "validation": validation,
            "dictionary_forecast_10y": forecast_10y,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": f"Ошибка: {str(e)}"}, status_code=500)


@app.get("/")
async def home():
    return FileResponse("index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)