# SkinCancer (Flask)

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set FLASK_DEBUG=1
python app.py
```

App runs on `http://localhost:5000`.

## Deploy (Render)

1. Push this project to GitHub.
2. Create a free MongoDB Atlas cluster and get a connection string.
3. In Render, create a **New > Blueprint** and select your GitHub repo (Render will read `render.yaml`).
4. Set environment variables in Render:
   - `MONGODB_URI`: your Atlas connection string
   - (optional) `MAIL_USERNAME`, `MAIL_PASSWORD` if you want email sending to work

Render will start the app with Gunicorn:

```bash
gunicorn app:app --bind 0.0.0.0:$PORT --timeout 180
```

