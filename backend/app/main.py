from fastapi import FastAPI
from routers import recordings

app = FastAPI()

app.include_router(recordings.router)

@app.get('/')
def get_root():
    return {'response': 'this is the home page'}