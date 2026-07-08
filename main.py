from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(

    title="Cost Efficient RAG",

    version="1.0.0",

    description="A lightweight Retrieval-Augmented Generation service using LanceDB.",

)

app.include_router(router)