from fastapi import FastAPI

from typing import List, Tuple, Dict

# Create a FastAPI app instance
app = FastAPI()

# Simple GET endpoint
@app.get("/")
# say_hello runs when /hello is visited
async def index():
   return {"message": "Hello World"}

@app.get('/hello/{name}')
async def hello(name):
   return {"name": name}

@app.get("/hello/{name}/{age}")
async def hello(name,age):
   return {"name": name, "age":age}