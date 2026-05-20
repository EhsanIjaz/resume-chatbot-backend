from litestar import Litestar, post
from litestar.config.cors import CORSConfig

from pydantic import BaseModel

from app.rag_chain import ask


cors_config = CORSConfig(
    allow_origins=["*"],
)


class ChatRequest(BaseModel):
    question: str


@post("/chat")
async def chat(data: ChatRequest) -> dict:

    answer = ask(data.question)

    return {
        "question": data.question,
        "answer": answer,
    }


app = Litestar(
    route_handlers=[chat],
    cors_config=cors_config,
)
