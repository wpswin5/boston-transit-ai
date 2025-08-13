"""
API module for the Boston Transport AI application.

This module contains the FastAPI application and API endpoints.
"""

__all__ = ["app"]

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Create FastAPI app
app = FastAPI(
    title="Boston Transport AI API",
    description="API for Boston transportation predictions and analytics",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include routers
from . import routes  # noqa: E402

# Include API routes
app.include_router(routes.router, prefix="/api/v1")
