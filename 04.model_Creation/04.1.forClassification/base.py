from pydantic import BaseModel

class BaseSchema(BaseModel):
    last_price : float
    