# Boston Transport AI

A city-scale predictive analytics platform for transportation in Boston, MA.

## 🚀 Features

- Real-time data collection from MBTA and other public APIs
- Predictive modeling for transportation modes and times
- Interactive visualizations and dashboards
- Automated model retraining
- Scalable microservices architecture

## 🛠️ Tech Stack

- **Backend**: FastAPI, Python 3.10+
- **Machine Learning**: PyTorch, scikit-learn
- **Data Processing**: Pandas, NumPy, Dask
- **Visualization**: Plotly, Folium, Dash
- **Infrastructure**: Docker, Redis, Kubernetes
- **Monitoring**: Prometheus, Grafana

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Docker and Docker Compose
- MBTA API key (optional for development)

### Local Development

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/boston-transport-ai.git
   cd boston-transport-ai
   ```

2. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and configuration
   ```

3. **Start the development environment**
   ```bash
   docker-compose up --build
   ```

4. **Access the services**
   - API Docs: http://localhost:8000/docs
   - Jupyter Lab: http://localhost:8888 (password: dev)
   - Redis Commander: http://localhost:8081

## 🏗 Project Structure

```
boston-transport-ai/
├── data/                       # Data storage
│   ├── raw/                   # Raw data from sources
│   ├── processed/             # Processed data
│   └── models/                # Trained models
│
├── notebooks/                 # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   └── 02_baseline_model.ipynb
│
├── src/                       # Source code
│   ├── data/                 # Data collection and processing
│   │   ├── collectors/       # Data collectors (MBTA, Waze, etc.)
│   │   └── processors/       # Data processing pipelines
│   │
│   ├── models/               # ML models
│   │   └── architectures/    # Model architectures
│   │
│   ├── visualization/        # Visualization components
│   └── api/                  # FastAPI application
│
└── tests/                    # Unit and integration tests
```

## 📊 Data Sources

- **MBTA API**: Real-time transit data
- **Waze**: Traffic and road conditions
- **OpenWeatherMap**: Weather data
- **City of Boston Open Data**: GIS and transportation data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MBTA for their public API
- Open source contributors
- The City of Boston for open data initiatives
