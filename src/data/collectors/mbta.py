"""
MBTA (Massachusetts Bay Transportation Authority) Data Collector

This module provides functionality to collect real-time data from the MBTA API.
"""
import os
import logging
from typing import Dict, List, Optional, Any
import aiohttp
import asyncio
from datetime import datetime, timezone

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MBTAClient:
    """Client for interacting with the MBTA API."""
    
    BASE_URL = "https://api-v3.mbta.com"
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the MBTA client.
        
        Args:
            api_key: Optional API key for MBTA API. If not provided, will use MBTA_API_KEY from environment.
        """
        self.api_key = api_key or os.getenv("MBTA_API_KEY")
        self.session = None
        self._headers = {
            "Accept": "application/vnd.api+json",
        }
        if self.api_key:
            self._headers["x-api-key"] = self.api_key
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(headers=self._headers)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    async def _make_request(self, endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        """Make a request to the MBTA API.
        
        Args:
            endpoint: API endpoint (e.g., '/predictions')
            params: Query parameters
            
        Returns:
            JSON response from the API
            
        Raises:
            aiohttp.ClientError: If the request fails
        """
        if not self.session:
            raise RuntimeError("Session not initialized. Use async with MBTAClient() as client:")
            
        url = f"{self.BASE_URL}{endpoint}"
        
        try:
            async with self.session.get(url, params=params) as response:
                response.raise_for_status()
                return await response.json()
        except aiohttp.ClientError as e:
            logger.error(f"Error making request to {url}: {e}")
            raise
    
    async def get_predictions(
        self, 
        stop_id: Optional[str] = None,
        route_id: Optional[str] = None,
        direction_id: Optional[int] = None,
        include: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Get predictions for a specific stop or route.
        
        Args:
            stop_id: Optional stop ID to filter predictions
            route_id: Optional route ID to filter predictions
            direction_id: Optional direction ID (0 or 1) to filter predictions
            include: Optional list of related resources to include
            
        Returns:
            Dictionary containing predictions data
        """
        params = {}
        
        if stop_id:
            params["filter[stop]"] = stop_id
        if route_id:
            params["filter[route]"] = route_id
        if direction_id is not None:
            params["filter[direction_id]"] = str(direction_id)
        if include:
            params["include"] = ",".join(include)
            
        return await self._make_request("/predictions", params=params)
    
    async def get_vehicles(
        self,
        route_id: Optional[str] = None,
        stop_id: Optional[str] = None,
        include: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Get real-time vehicle positions.
        
        Args:
            route_id: Optional route ID to filter vehicles
            stop_id: Optional stop ID to filter vehicles
            include: Optional list of related resources to include
            
        Returns:
            Dictionary containing vehicle data
        """
        params = {}
        
        if route_id:
            params["filter[route]"] = route_id
        if stop_id:
            params["filter[stop]"] = stop_id
        if include:
            params["include"] = ",".join(include)
            
        return await self._make_request("/vehicles", params=params)
    
    async def get_routes(
        self,
        route_types: Optional[List[int]] = None,
        include: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Get MBTA routes.
        
        Args:
            route_types: Optional list of route types to filter by
                        0: Light Rail, 1: Heavy Rail, 2: Commuter Rail, 3: Bus, 4: Ferry
            include: Optional list of related resources to include
            
        Returns:
            Dictionary containing route data
        """
        params = {}
        
        if route_types:
            params["filter[type]"] = ",".join(map(str, route_types))
        if include:
            params["include"] = ",".join(include)
            
        return await self._make_request("/routes", params=params)

# Example usage:
# async def example():
#     async with MBTAClient() as client:
#         # Get predictions for a specific stop
#         predictions = await client.get_predictions(
#             stop_id="place-davis",
#             include=["trip", "stop"]
#         )
#         
#         # Get all subway vehicles
#         vehicles = await client.get_vehicles(
#             route_type=[0, 1],  # Light Rail and Heavy Rail
#             include=["trip", "stop"]
#         )
#         
#         # Get all subway routes
#         routes = await client.get_routes(
#             route_types=[0, 1],  # Light Rail and Heavy Rail
#             include=["line"]
#         )
