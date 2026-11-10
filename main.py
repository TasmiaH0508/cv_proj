from fastapi import FastAPI

from typing import List, Tuple, Dict

# Create a FastAPI app instance
app = FastAPI()

fake_items_db = [{"item_name": "Foo"}, {"item_name": "Bar"}, {"item_name": "Baz"}]

# Simple GET endpoint
@app.get("/")
# say_hello runs when /hello is visited
async def index():
   return {"message": "Hello World"}

@app.get("/items/")
# so the query will be something like: /items/?skip=0&limit=10
# why the type conversion is useful here: since python will understand 0 and 1 to be strings
async def read_item(skip: int = 0, limit: int = 10):
    return fake_items_db[skip : skip + limit]

@app.get('/items/{item_id}')
# in this case, the query string will be: /items/<item_id>?short=1
async def read_item(item_id: str, q: str | None = None, short: bool = False):
    item = {"item_id": item_id}
    if q:
        item.update({"q": q})
    if not short:
        item.update(
            {"description": "This is an amazing item that has a long description"}
        )
    return item

# will match with this first
@app.get("/users/me")
async def read_user_me():
    return {"user_id": "the current user"}

@app.get("/users/{user_id}")
async def read_user(user_id: str):
    return {"user_id": user_id}