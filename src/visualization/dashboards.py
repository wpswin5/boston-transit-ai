"""
Interactive dashboards for transportation data visualization.

This module provides functions for creating interactive dashboards using Plotly Dash.
"""
from typing import Dict, List, Optional, Any
import dash
from dash import dcc, html, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# Default colors for visualizations
DEFAULT_COLORS = px.colors.qualitative.Plotly

def create_transport_dashboard(
    data: pd.DataFrame,
    title: str = "Transportation Dashboard",
    map_columns: Optional[Dict[str, str]] = None,
    time_column: Optional[str] = None,
    value_columns: Optional[List[str]] = None,
    categorical_columns: Optional[List[str]] = None,
    height: int = 800,
    theme: str = "plotly_white"
) -> dash.Dash:
    """Create an interactive transportation dashboard.
    
    Args:
        data: DataFrame containing the transportation data
        title: Dashboard title
        map_columns: Dictionary mapping standard column names to actual column names
                     (e.g., {'latitude': 'lat', 'longitude': 'lon'})
        time_column: Name of the time column for time series visualization
        value_columns: List of numerical columns for visualization
        categorical_columns: List of categorical columns for filtering
        height: Height of the dashboard in pixels
        theme: Plotly theme to use
        
    Returns:
        dash.Dash application instance
    """
    # Set default columns if not provided
    if map_columns is None:
        map_columns = {
            'latitude': 'latitude',
            'longitude': 'longitude',
            'id': 'id'
        }
    
    if value_columns is None:
        value_columns = [
            col for col in data.columns 
            if pd.api.types.is_numeric_dtype(data[col]) and 
               col not in map_columns.values()
        ][:5]
    
    if categorical_columns is None:
        categorical_columns = [
            col for col in data.columns 
            if pd.api.types.is_string_dtype(data[col]) or 
               pd.api.types.is_categorical_dtype(data[col])
        ][:3]
    
    # Initialize the Dash app
    app = dash.Dash(__name__, title=title)
    
    # Define the layout
    app.layout = html.Div([
        # Header
        html.Div([
            html.H1(title, style={'textAlign': 'center'}),
            html.P("Interactive dashboard for transportation data analysis", 
                  style={'textAlign': 'center'}),
        ], className='row'),
        
        # Filters
        html.Div([
            # Time range selector if time column is available
            html.Div([
                html.Label('Time Range'),
                dcc.DatePickerRange(
                    id='date-range',
                    min_date_allowed=data[time_column].min() if time_column else None,
                    max_date_allowed=data[time_column].max() if time_column else None,
                    start_date=data[time_column].min() if time_column else None,
                    end_date=data[time_column].max() if time_column else None,
                    display_format='YYYY-MM-DD'
                ) if time_column else html.Div()
            ], className='three columns'),
            
            # Categorical filters
            *[html.Div([
                html.Label(f'Filter by {col}'),
                dcc.Dropdown(
                    id=f'filter-{col}',
                    options=[{'label': str(val), 'value': val} 
                            for val in sorted(data[col].unique())],
                    multi=True,
                    placeholder=f'Select {col}'
                )
            ], className='three columns') 
            for col in categorical_columns]
        ], className='row', style={'marginBottom': '20px'}),
        
        # Main content
        html.Div([
            # Map
            html.Div([
                dcc.Graph(
                    id='map',
                    style={'height': f'{height//2}px'}
                )
            ], className='twelve columns', style={'marginBottom': '20px'}),
            
            # Time series and metrics
            html.Div([
                # Time series
                html.Div([
                    dcc.Graph(
                        id='time-series',
                        style={'height': f'{height//2}px'}
                    )
                ], className='eight columns'),
                
                # Metrics and distribution
                html.Div([
                    dcc.Dropdown(
                        id='metric-selector',
                        options=[{'label': col, 'value': col} 
                                for col in value_columns],
                        value=value_columns[0] if value_columns else None,
                        clearable=False
                    ),
                    dcc.Graph(
                        id='metric-distribution',
                        style={'height': f'{height//2 - 50}px'}
                    )
                ], className='four columns')
            ], className='row')
        ])
    ])
    
    # Define callbacks
    @app.callback(
        Output('map', 'figure'),
        [Input('date-range', 'start_date'),
         Input('date-range', 'end_date')] +
        [Input(f'filter-{col}', 'value') for col in categorical_columns]
    )
    def update_map(start_date, end_date, *filters):
        # Filter data based on inputs
        filtered_data = data.copy()
        
        # Apply time filter
        if time_column and start_date and end_date:
            filtered_data = filtered_data[
                (filtered_data[time_column] >= start_date) & 
                (filtered_data[time_column] <= end_date)
            ]
        
        # Apply categorical filters
        for col, values in zip(categorical_columns, filters):
            if values:  # If any values are selected
                filtered_data = filtered_data[filtered_data[col].isin(values)]
        
        # Create map
        fig = go.Figure()
        
        # Add scatter plot for points
        if len(filtered_data) > 0:
            fig.add_trace(
                go.Scattermapbox(
                    lat=filtered_data[map_columns['latitude']],
                    lon=filtered_data[map_columns['longitude']],
                    mode='markers',
                    marker=go.scattermapbox.Marker(
                        size=9,
                        color='blue',
                        opacity=0.7
                    ),
                    text=filtered_data[map_columns['id']] if 'id' in map_columns else None,
                    hoverinfo='text',
                    customdata=filtered_data[[c for c in categorical_columns if c in filtered_data.columns]]
                )
            )
        
        # Update layout
        fig.update_layout(
            mapbox_style="open-street-map",
            mapbox_zoom=12,
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            mapbox={
                'center': {
                    'lat': filtered_data[map_columns['latitude']].mean() if len(filtered_data) > 0 else 42.3601,
                    'lon': filtered_data[map_columns['longitude']].mean() if len(filtered_data) > 0 else -71.0589
                }
            }
        )
        return fig
    
    @app.callback(
        Output('time-series', 'figure'),
        [Input('metric-selector', 'value'),
         Input('date-range', 'start_date'),
         Input('date-range', 'end_date')] +
        [Input(f'filter-{col}', 'value') for col in categorical_columns]
    )
    def update_time_series(selected_metric, start_date, end_date, *filters):
        # Filter data based on inputs
        filtered_data = data.copy()
        
        # Apply time filter
        if time_column and start_date and end_date:
            filtered_data = filtered_data[
                (filtered_data[time_column] >= start_date) & 
                (filtered_data[time_column] <= end_date)
            ]
        
        # Apply categorical filters
        for col, values in zip(categorical_columns, filters):
            if values:
                filtered_data = filtered_data[filtered_data[col].isin(values)]
        
        # Create time series figure
        fig = go.Figure()
        
        if time_column and selected_metric and len(filtered_data) > 0:
            time_series = filtered_data.groupby(time_column)[selected_metric].mean().reset_index()
            
            fig.add_trace(
                go.Scatter(
                    x=time_series[time_column],
                    y=time_series[selected_metric],
                    mode='lines+markers',
                    name=selected_metric
                )
            )
            
            fig.update_layout(
                title=f"{selected_metric} over time",
                xaxis_title="Time",
                yaxis_title=selected_metric,
                showlegend=True
            )
        else:
            fig.update_layout(
                title="No data available for the selected filters",
                xaxis={"visible": False},
                yaxis={"visible": False},
                annotations=[{
                    "text": "No data available",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 20}
                }]
            )
        
        return fig
    
    @app.callback(
        Output('metric-distribution', 'figure'),
        [Input('metric-selector', 'value')] +
        [Input(f'filter-{col}', 'value') for col in categorical_columns]
    )
    def update_distribution(selected_metric, *filters):
        # Filter data based on inputs
        filtered_data = data.copy()
        
        # Apply categorical filters
        for col, values in zip(categorical_columns, filters):
            if values:
                filtered_data = filtered_data[filtered_data[col].isin(values)]
        
        # Create distribution figure
        fig = go.Figure()
        
        if selected_metric and len(filtered_data) > 0:
            fig.add_trace(
                go.Histogram(
                    x=filtered_data[selected_metric],
                    name=selected_metric,
                    opacity=0.7
                )
            )
            
            fig.update_layout(
                title=f"Distribution of {selected_metric}",
                xaxis_title=selected_metric,
                yaxis_title="Count",
                showlegend=False
            )
        else:
            fig.update_layout(
                title="No data available for the selected filters",
                xaxis={"visible": False},
                yaxis={"visible": False},
                annotations=[{
                    "text": "No data available",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 20}
                }]
            )
        
        return fig
    
    return app
