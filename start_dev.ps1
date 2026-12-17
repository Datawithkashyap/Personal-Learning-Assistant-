.\.venv\Scripts\Activate.ps1
docker start pla_postgres | Out-Null
uvicorn app.main:app --reload --host 127.0.0.1 --port 8010
