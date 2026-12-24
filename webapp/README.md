# YouTube Views Predictor: website

The website of the project: a visitor describes a video and sees how many views the project's models expect,
and teachers or recruiters can read how the models were built and explore the data.

- **Backend:** FastAPI. Loads the two final models of the notebook once at startup and serves the API and the built site.
- **Frontend:** React + Vite + TypeScript + Tailwind CSS.
- **One command** runs the whole site: `python -m webapp`.

| Page | What it does |
|---|---|
| Test your video (`/`) | Form plus a live video card with the predicted views, likely range, views per day, chance of being popular, a histogram of 2,395 real videos, the factors that raised or lowered the prediction, and side-by-side comparison of up to 3 versions |
| How it works (`/how-it-works`) | The project as a short story: question, data, steps, comparison of all models, final test, why Lasso and Logistic Regression, limitations |
| Explore data (`/explore`) | Filters for category, duration and channel size, an interactive chart and a sortable, searchable, paginated table |

## The models

Nothing was retrained or changed. The site uses the models selected in the notebook:

- **Lasso** (alpha 0.05) predicting `log(1 + views)`. The likely range is the prediction ± the channel-grouped error (1.348 in log units, about 3.9× either way).
- **Logistic Regression** (C 1, balanced class weights) predicting "popular" (at least 90,298 views per day, the top 20% of training videos), with the 0.56 decision threshold.
- Same preprocessing pipeline as the notebook (median imputation, scaling, one-hot category with `min_frequency=20`), fitted on the training + validation channels.

The project never saved fitted models, so `webapp/scripts/build_models.py` does that exact fit once and stores it in
`webapp/models/` (`lasso_views.joblib`, `logreg_popular.joblib`, `model_meta.json`). The API only loads these files.
If they are missing, or were saved with another scikit-learn version, the server rebuilds them once at startup with the same code.

The feature preparation (`webapp/backend/model_service.py`, `prepare_features`) follows section 6 of the notebook.
"Upload day" is the day of the week (`publish_weekday`); the upload month (`publish_month`) is the month of
*today minus days after upload*; "days after upload" gives `log_age_days`.

## Install

Requires **Python 3.12+** and, only to rebuild the frontend, **Node.js 22+**. Download the project first:

```bash
git clone https://github.com/Sergwerty/youtube-views-prediction-ml.git
cd youtube-views-prediction-ml
```

Then, in a terminal opened in the project folder
(the folder that contains `data/` and `webapp/`):

```bash
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\activate
pip install -r webapp/requirements-dev.txt

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r webapp/requirements-dev.txt
```

The built frontend is already in `webapp/frontend/dist`. To rebuild it after changing the frontend:

```bash
cd webapp/frontend
npm install
npm run build
cd ../..
```

## Run

```bash
python -m webapp
```

Open http://127.0.0.1:8000. Use `set PORT=9000` (Windows) or `PORT=9000 python -m webapp` to change the port.

**Frontend development with hot reload:** run `python -m webapp` in one terminal and `npm run dev` in `webapp/frontend`
in another, then open http://localhost:5173 (Vite forwards `/api` to port 8000).

## Test

```bash
python -m pytest webapp/tests        # API, acceptance test and parity with the notebook
cd webapp/frontend && npm test       # number and duration parsing
```

- `test_acceptance.py`: the reference video (How Black Holes Really Work, Science & Technology, 15 min, 2M subscribers,
  12 tags, uploaded 2026-11-16, 30 days after upload) must give 146.0K views, a range of 37.9K to 562.1K, 4.9K per day
  and an 18.2% chance of being popular, the values checked against the notebook's final models.
- `test_model_parity.py`: rebuilds the 15 features of all 2,395 videos from their raw fields and compares them with
  `data/youtube_features.csv`, and checks the predictions for the 461 test videos against `data/youtube_test_predictions.csv`.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/predict` | Body: `title`, `category`, `duration_seconds`, `subscribers`, `days_after_upload`, `upload_weekday` (0 = Monday), optional `upload_month` or `upload_date`, `n_tags`, `description`. Returns views, range, views per day, popularity, plain-language factors for both models and warnings. |
| GET | `/api/results` | Dataset facts, model comparison tables, final test, robustness, coefficients, histogram and examples, all read from `data/` and the models |
| GET | `/api/explore` | All videos. Optional filters: `category` (repeatable), `min_duration`, `max_duration` (minutes), `min_subscribers`, `max_subscribers`, `q` |

Interactive API docs: http://127.0.0.1:8000/docs

## Deploy

### Vercel

`pyproject.toml` and `vercel.json` in the project folder tell Vercel how to run the site, so nothing has to be configured by hand:
on [vercel.com/new](https://vercel.com/new) import the GitHub repository, keep every setting as it is and press **Deploy**.
Vercel then redeploys the site after every push to `main`. The first visit after a quiet period can take several seconds,
because the server has to load the models again. When a version changes in `webapp/requirements.txt`, change it in `pyproject.toml` too.

### Docker

The `Dockerfile` in the project folder builds the frontend and runs the API in one image:

```bash
docker build -t views-predictor .
docker run -p 8000:8000 views-predictor
```

Any host that runs a Dockerfile works, for example:

- **Render:** New → Web Service → connect the GitHub repository → Runtime "Docker". Render sets `PORT`, which the image uses.
- **Railway / Fly.io / Google Cloud Run:** point them at the repository (or run `fly launch` / `gcloud run deploy --source .`); they detect the Dockerfile.

The image contains only the data files the site reads and the saved models. It needs about 300 MB of memory.

## Structure

```
webapp/
├── __main__.py            # python -m webapp
├── backend/
│   ├── main.py            # FastAPI app: /api/predict, /api/results, /api/explore + the built site
│   ├── model_service.py   # loading the models, feature preparation, explanations
│   └── project_data.py    # results and explorer data, read from data/
├── models/                # the saved final models (from scripts/build_models.py)
├── scripts/build_models.py
├── tests/
├── frontend/              # React + Vite + TypeScript + Tailwind
│   ├── src/pages/         # TestVideo, HowItWorks, ExploreData
│   ├── src/components/    # form fields, result, charts
│   └── dist/              # built site served by FastAPI
├── requirements.txt
└── requirements-dev.txt
```

Student project. Not affiliated with YouTube.
