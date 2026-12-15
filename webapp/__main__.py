"""Run the whole site with one command from the project folder:   python -m webapp"""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run("webapp.backend.main:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
