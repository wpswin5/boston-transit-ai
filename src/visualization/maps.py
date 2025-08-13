"""
Map visualization utilities for transportation data.

This module provides functions for creating interactive maps with transportation data.
"""
from typing import Optional, List, Dict, Any, Union
import folium
from folium import plugins
import pandas as pd
import numpy as np
from pathlib import Path
import webbrowser
import tempfile

# Boston coordinates (default center)
BOSTON_COORDS = (42.3601, -71.0589)
DEFAULT_ZOOM = 13


def create_basemap(
    location: tuple = BOSTON_COORDS,
    zoom_start: int = DEFAULT_ZOOM,
    tiles: str = "OpenStreetMap",
    **kwargs
) -> folium.Map:
    """Create a base map centered on Boston.
    
    Args:
        location: (lat, lon) coordinates for the map center
        zoom_start: Initial zoom level
        tiles: Map tile set to use
        **kwargs: Additional arguments to pass to folium.Map
        
    Returns:
        folium.Map instance
    """
    return folium.Map(
        location=location,
        zoom_start=zoom_start,
        tiles=tiles,
        control_scale=True,
        **kwargs
    )


def add_markers(
    m: folium.Map,
    data: pd.DataFrame,
    lat_col: str = 'latitude',
    lon_col: str = 'longitude',
    popup_cols: Optional[List[str]] = None,
    color: str = 'blue',
    radius: int = 5,
    **kwargs
) -> folium.Map:
    """Add markers to a map from a DataFrame.
    
    Args:
        m: folium.Map instance
        data: DataFrame containing marker data
        lat_col: Name of the latitude column
        lon_col: Name of the longitude column
        popup_cols: List of columns to include in popup
        color: Color of the markers
        radius: Radius of the markers (for CircleMarker)
        **kwargs: Additional arguments to pass to CircleMarker
        
    Returns:
        Updated folium.Map instance
    """
    if popup_cols is None:
        popup_cols = []
    
    for _, row in data.iterrows():
        if pd.notna(row[lat_col]) and pd.notna(row[lon_col]):
            # Create popup content
            popup_content = []
            for col in popup_cols:
                if col in row:
                    popup_content.append(f"<b>{col}:</b> {row[col]}")
            
            popup = folium.Popup(
                "<br>".join(popup_content),
                max_width=300
            )
            
            # Add marker
            folium.CircleMarker(
                location=[row[lat_col], row[lon_col]],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.7,
                popup=popup,
                **kwargs
            ).add_to(m)
    
    return m


def add_heatmap(
    m: folium.Map,
    data: Union[pd.DataFrame, np.ndarray],
    lat_col: str = 'latitude',
    lon_col: str = 'longitude',
    weight_col: Optional[str] = None,
    radius: int = 15,
    blur: int = 10,
    max_zoom: int = 13,
    **kwargs
) -> folium.Map:
    """Add a heatmap layer to the map.
    
    Args:
        m: folium.Map instance
        data: DataFrame or array containing heatmap data
        lat_col: Name of the latitude column (if data is a DataFrame)
        lon_col: Name of the longitude column (if data is a DataFrame)
        weight_col: Name of the weight column (if data is a DataFrame)
        radius: Radius of each point in the heatmap
        blur: Amount of blur
        max_zoom: The zoom level where the points reach maximum intensity
        **kwargs: Additional arguments to pass to HeatMap
        
    Returns:
        Updated folium.Map instance
    """
    # Prepare heat data
    if isinstance(data, pd.DataFrame):
        heat_data = data[[lat_col, lon_col]].values.tolist()
        
        # Add weights if specified
        if weight_col is not None and weight_col in data.columns:
            weights = data[weight_col].values.tolist()
            heat_data = [[row[0], row[1], weight] for row, weight in zip(heat_data, weights)]
    else:
        heat_data = data.tolist()
    
    # Add heatmap
    heat_map = plugins.HeatMap(
        heat_data,
        radius=radius,
        blur=blur,
        max_zoom=max_zoom,
        **kwargs
    )
    
    m.add_child(heat_map)
    return m


def add_route(
    m: folium.Map,
    coordinates: List[tuple],
    color: str = 'blue',
    weight: int = 5,
    opacity: float = 0.7,
    popup: Optional[str] = None,
    **kwargs
) -> folium.Map:
    """Add a route to the map.
    
    Args:
        m: folium.Map instance
        coordinates: List of (lat, lon) tuples representing the route
        color: Color of the route line
        weight: Width of the route line
        opacity: Opacity of the route line
        popup: Popup text for the route
        **kwargs: Additional arguments to pass to PolyLine
        
    Returns:
        Updated folium.Map instance
    """
    if len(coordinates) < 2:
        return m
    
    # Create line
    line = folium.PolyLine(
        locations=coordinates,
        color=color,
        weight=weight,
        opacity=opacity,
        popup=popup,
        **kwargs
    )
    
    line.add_to(m)
    return m


def show_map(m: folium.Map, filename: Optional[str] = None) -> None:
    """Display a folium map.
    
    Args:
        m: folium.Map instance
        filename: Optional filename to save the map
    """
    if filename:
        m.save(filename)
        webbrowser.open(f'file://{Path(filename).resolve()}')
    else:
        # Create a temporary file to display the map
        with tempfile.NamedTemporaryFile(delete=False, suffix='.html') as f:
            temp_path = f.name
        
        m.save(temp_path)
        webbrowser.open(f'file://{temp_path}')


def plot_transport_routes(
    routes_data: pd.DataFrame,
    route_id_col: str = 'route_id',
    lat_col: str = 'latitude',
    lon_col: str = 'longitude',
    color_map: Optional[Dict[Any, str]] = None,
    **kwargs
) -> folium.Map:
    """Plot multiple transportation routes on a map.
    
    Args:
        routes_data: DataFrame containing route data
        route_id_col: Column name containing route identifiers
        lat_col: Name of the latitude column
        lon_col: Name of the longitude column
        color_map: Dictionary mapping route IDs to colors
        **kwargs: Additional arguments to pass to create_basemap
        
    Returns:
        folium.Map instance with routes plotted
    """
    # Create base map
    m = create_basemap(**kwargs)
    
    # Default color map if none provided
    if color_map is None:
        unique_routes = routes_data[route_id_col].unique()
        colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'lightred',
                 'darkblue', 'darkgreen', 'cadetblue', 'darkpurple', 'pink',
                 'lightblue', 'lightgreen', 'gray', 'black']
        color_map = {route: colors[i % len(colors)] for i, route in enumerate(unique_routes)}
    
    # Add each route
    for route_id, group in routes_data.groupby(route_id_col):
        color = color_map.get(route_id, 'blue')
        
        # Sort by sequence if available
        if 'sequence' in group.columns:
            group = group.sort_values('sequence')
        
        # Get coordinates
        coordinates = list(zip(group[lat_col], group[lon_col]))
        
        # Add route to map
        add_route(
            m,
            coordinates=coordinates,
            color=color,
            popup=f"Route: {route_id}",
            weight=3
        )
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    return m
