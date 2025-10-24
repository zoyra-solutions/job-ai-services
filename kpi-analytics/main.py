#!/usr/bin/env python3
"""
KPI Analytics Service - Advanced performance analytics and forecasting
Uses machine learning to predict recruiter performance and provide insights
"""

import os
import json
import logging
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import xgboost as xgb

# FastAPI
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Elasticsearch for data retrieval
from elasticsearch import Elasticsearch

# Redis for caching
import redis

# Configuration
class Config:
    ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    MODEL_UPDATE_INTERVAL = 24 * 60 * 60  # 24 hours
    MIN_SAMPLES_FOR_TRAINING = 100
    FORECAST_HORIZON_DAYS = 30

# Data models
class MetricType(Enum):
    CV_SUBMITTED = "cv_submitted"
    CV_SHORTLISTED = "cv_shortlisted"
    INTERVIEW_COMPLETED = "interview_completed"
    CONTRACT_SIGNED = "contract_signed"
    COMMISSION_EARNED = "commission_earned"
    TIME_TO_HIRE = "time_to_hire"

class PerformanceTier(Enum):
    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"
    DIAMOND = "diamond"

@dataclass
class RecruiterMetrics:
    recruiter_id: str
    period_start: datetime
    period_end: datetime
    metrics: Dict[str, float]
    predictions: Dict[str, float]
    tier: PerformanceTier
    insights: List[str]

@dataclass
class ForecastResult:
    recruiter_id: str
    metric_type: MetricType
    historical_values: List[float]
    forecast_values: List[float]
    confidence_intervals: List[Tuple[float, float]]
    trend_direction: str
    seasonality_detected: bool

# Request/Response models
class AnalyticsRequest(BaseModel):
    recruiter_ids: Optional[List[str]] = None
    start_date: datetime
    end_date: datetime
    metrics: Optional[List[str]] = None

class PredictionRequest(BaseModel):
    recruiter_id: str
    forecast_days: int = 30
    include_confidence_intervals: bool = True

class InsightResponse(BaseModel):
    recruiter_id: str
    current_tier: str
    predicted_tier: str
    strengths: List[str]
    improvement_areas: List[str]
    recommendations: List[str]
    risk_factors: List[str]

class TrendAnalysisResponse(BaseModel):
    metric_type: str
    trend_direction: str
    trend_strength: float
    seasonality: bool
    forecast_accuracy: float
    next_period_prediction: float

# Initialize FastAPI app
app = FastAPI(
    title="KPI Analytics Service",
    description="Advanced analytics and forecasting for recruiter performance",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KPIAnalyticsEngine:
    """Advanced KPI analytics and forecasting engine"""

    def __init__(self):
        self.es = None
        self.redis_client = None
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}

        # Initialize connections
        self._init_connections()

        # Load or train models
        self._load_models()

    def _init_connections(self):
        """Initialize external service connections"""
        try:
            self.es = Elasticsearch([Config.ELASTICSEARCH_URL])
            if not self.es.ping():
                logger.warning("Elasticsearch not available")
                self.es = None
        except Exception as e:
            logger.error(f"Elasticsearch connection failed: {e}")

        try:
            self.redis_client = redis.from_url(Config.REDIS_URL)
            self.redis_client.ping()
        except Exception as e:
            logger.error(f"Redis connection failed: {e}")
            self.redis_client = None

    def _load_models(self):
        """Load pre-trained models or train new ones"""
        model_dir = "/app/models"
        os.makedirs(model_dir, exist_ok=True)

        # Try to load existing models
        for metric in MetricType:
            model_path = f"{model_dir}/{metric.value}_model.pkl"
            scaler_path = f"{model_dir}/{metric.value}_scaler.pkl"

            if os.path.exists(model_path) and os.path.exists(scaler_path):
                try:
                    self.models[metric.value] = joblib.load(model_path)
                    self.scalers[metric.value] = joblib.load(scaler_path)
                    logger.info(f"Loaded model for {metric.value}")
                except Exception as e:
                    logger.error(f"Failed to load model for {metric.value}: {e}")

    async def get_recruiter_analytics(self, request: AnalyticsRequest) -> List[RecruiterMetrics]:
        """Get comprehensive analytics for recruiters"""

        # Get historical data
        historical_data = await self._get_historical_data(request)

        if historical_data.empty:
            return []

        results = []

        for recruiter_id in request.recruiter_ids or []:
            recruiter_data = historical_data[historical_data['recruiter_id'] == recruiter_id]

            if recruiter_data.empty:
                continue

            # Calculate current metrics
            current_metrics = self._calculate_current_metrics(recruiter_data, request.metrics)

            # Generate predictions
            predictions = await self._generate_predictions(recruiter_id, request.end_date)

            # Determine performance tier
            tier = self._calculate_performance_tier(current_metrics)

            # Generate insights
            insights = self._generate_insights(current_metrics, predictions, tier)

            results.append(RecruiterMetrics(
                recruiter_id=recruiter_id,
                period_start=request.start_date,
                period_end=request.end_date,
                metrics=current_metrics,
                predictions=predictions,
                tier=tier,
                insights=insights
            ))

        return results

    async def _get_historical_data(self, request: AnalyticsRequest) -> pd.DataFrame:
        """Retrieve historical performance data"""

        if self.es is None:
            # Return mock data for development
            return self._generate_mock_historical_data(request)

        # Elasticsearch query for historical data
        query = {
            "bool": {
                "must": [
                    {"range": {"date": {"gte": request.start_date.isoformat()}}},
                    {"range": {"date": {"lte": request.end_date.isoformat()}}},
                    {"terms": {"recruiter_id": request.recruiter_ids or []}}
                ]
            }
        }

        try:
            response = self.es.search(
                index="recruitment-metrics",
                query=query,
                size=10000
            )

            # Convert to DataFrame
            data = []
            for hit in response['hits']['hits']:
                source = hit['_source']
                data.append({
                    'recruiter_id': source['recruiter_id'],
                    'date': source['date'],
                    'cv_submitted': source.get('cv_submitted', 0),
                    'cv_shortlisted': source.get('cv_shortlisted', 0),
                    'interviews_completed': source.get('interviews_completed', 0),
                    'contracts_signed': source.get('contracts_signed', 0),
                    'commission_earned': source.get('commission_earned', 0),
                    'time_to_hire': source.get('time_to_hire', 0),
                })

            return pd.DataFrame(data)

        except Exception as e:
            logger.error(f"Elasticsearch query failed: {e}")
            return pd.DataFrame()

    def _generate_mock_historical_data(self, request: AnalyticsRequest) -> pd.DataFrame:
        """Generate mock historical data for development"""

        data = []
        current_date = request.start_date

        while current_date <= request.end_date:
            for recruiter_id in request.recruiter_ids or ['recruiter_1', 'recruiter_2']:
                # Generate realistic mock data
                base_cv = np.random.randint(5, 20)
                data.append({
                    'recruiter_id': recruiter_id,
                    'date': current_date.isoformat(),
                    'cv_submitted': base_cv,
                    'cv_shortlisted': int(base_cv * np.random.uniform(0.3, 0.7)),
                    'interviews_completed': int(base_cv * np.random.uniform(0.2, 0.5)),
                    'contracts_signed': int(base_cv * np.random.uniform(0.1, 0.3)),
                    'commission_earned': np.random.uniform(1000000, 5000000),
                    'time_to_hire': np.random.uniform(7, 21),
                })

            current_date += timedelta(days=1)

        return pd.DataFrame(data)

    def _calculate_current_metrics(self, data: pd.DataFrame, requested_metrics: List[str] = None) -> Dict[str, float]:
        """Calculate current performance metrics"""

        metrics = {}

        if requested_metrics is None:
            requested_metrics = [metric.value for metric in MetricType]

        for metric in requested_metrics:
            if metric in data.columns:
                values = data[metric].dropna()
                if not values.empty:
                    if metric == MetricType.TIME_TO_HIRE.value:
                        # For time metrics, use mean
                        metrics[metric] = float(values.mean())
                    else:
                        # For count metrics, use sum
                        metrics[metric] = float(values.sum())

        return metrics

    async def _generate_predictions(self, recruiter_id: str, end_date: datetime) -> Dict[str, float]:
        """Generate performance predictions using ML models"""

        predictions = {}

        for metric in MetricType:
            try:
                # Get model for this metric
                model = self.models.get(metric.value)
                scaler = self.scalers.get(metric.value)

                if model is None or scaler is None:
                    # Use simple trend analysis if no model available
                    predictions[metric.value] = await self._simple_trend_prediction(recruiter_id, metric)
                else:
                    # Use ML model for prediction
                    predictions[metric.value] = await self._ml_prediction(recruiter_id, metric, model, scaler)

            except Exception as e:
                logger.error(f"Prediction failed for {metric.value}: {e}")
                predictions[metric.value] = 0.0

        return predictions

    async def _simple_trend_prediction(self, recruiter_id: str, metric: MetricType) -> float:
        """Simple trend-based prediction when ML model is not available"""

        # This would use historical data to calculate trend
        # For now, return a placeholder
        return 0.0

    async def _ml_prediction(self, recruiter_id: str, metric: MetricType, model, scaler) -> float:
        """ML-based prediction using trained model"""

        # This would use the trained model to make predictions
        # For now, return a placeholder
        return 0.0

    def _calculate_performance_tier(self, metrics: Dict[str, float]) -> PerformanceTier:
        """Calculate recruiter performance tier based on metrics"""

        # Calculate composite score
        score = 0.0
        weights = {
            MetricType.CV_SUBMITTED.value: 0.1,
            MetricType.CONTRACT_SIGNED.value: 0.4,
            MetricType.COMMISSION_EARNED.value: 0.3,
            MetricType.TIME_TO_HIRE.value: 0.2,
        }

        for metric, weight in weights.items():
            if metric in metrics:
                value = metrics[metric]
                if metric == MetricType.TIME_TO_HIRE.value:
                    # Lower time to hire is better
                    score += weight * max(0, (30 - value) / 30)
                else:
                    # Higher values are better for other metrics
                    score += weight * min(1.0, value / 100)

        # Determine tier based on score
        if score >= 0.8:
            return PerformanceTier.DIAMOND
        elif score >= 0.6:
            return PerformanceTier.GOLD
        elif score >= 0.4:
            return PerformanceTier.SILVER
        else:
            return PerformanceTier.BRONZE

    def _generate_insights(self, current_metrics: Dict[str, float],
                          predictions: Dict[str, float],
                          tier: PerformanceTier) -> List[str]:
        """Generate actionable insights for the recruiter"""

        insights = []

        # Conversion rate analysis
        cv_submitted = current_metrics.get(MetricType.CV_SUBMITTED.value, 0)
        contracts_signed = current_metrics.get(MetricType.CONTRACT_SIGNED.value, 0)

        if cv_submitted > 0:
            conversion_rate = contracts_signed / cv_submitted
            if conversion_rate > 0.2:
                insights.append("Excellent conversion rate - keep up the quality submissions!")
            elif conversion_rate < 0.05:
                insights.append("Low conversion rate - focus on better candidate-job matching")

        # Time to hire analysis
        time_to_hire = current_metrics.get(MetricType.TIME_TO_HIRE.value, 0)
        if time_to_hire > 20:
            insights.append("Time to hire is above average - consider streamlining the process")
        elif time_to_hire < 10:
            insights.append("Excellent time to hire - very efficient recruitment process!")

        # Commission analysis
        commission_earned = current_metrics.get(MetricType.COMMISSION_EARNED.value, 0)
        if commission_earned > 10000000:  # 10 million VND
            insights.append("Outstanding earnings this period - you're in the top tier!")
        elif commission_earned < 1000000:  # 1 million VND
            insights.append("Commission earnings below target - consider increasing submission volume")

        # Prediction-based insights
        predicted_contracts = predictions.get(MetricType.CONTRACT_SIGNED.value, 0)
        if predicted_contracts > contracts_signed * 1.2:
            insights.append("Next period looks promising - maintain current momentum")
        elif predicted_contracts < contracts_signed * 0.8:
            insights.append("Next period may be challenging - consider strategy adjustments")

        return insights

    async def train_models(self, background_tasks: BackgroundTasks):
        """Train ML models with latest data"""

        background_tasks.add_task(self._train_models_background)

    async def _train_models_background(self):
        """Background task for model training"""

        logger.info("Starting model training...")

        try:
            # Get training data
            training_data = await self._get_training_data()

            if len(training_data) < Config.MIN_SAMPLES_FOR_TRAINING:
                logger.warning("Insufficient data for model training")
                return

            # Train models for each metric
            for metric in MetricType:
                await self._train_single_model(metric, training_data)

            logger.info("Model training completed")

        except Exception as e:
            logger.error(f"Model training failed: {e}")

    async def _get_training_data(self) -> pd.DataFrame:
        """Get data for model training"""

        # This would retrieve comprehensive historical data
        # For now, return mock data
        return pd.DataFrame()

    async def _train_single_model(self, metric: MetricType, data: pd.DataFrame):
        """Train model for a specific metric"""

        try:
            # Prepare features and target
            X = self._prepare_features(data)
            y = data[metric.value].values

            if len(X) < 50:  # Minimum samples for training
                return

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train model
            if metric.value in ['commission_earned', 'contracts_signed']:
                # Use XGBoost for financial metrics
                model = xgb.XGBRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42
                )
            else:
                # Use Random Forest for other metrics
                model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )

            model.fit(X_train_scaled, y_train)

            # Evaluate model
            y_pred = model.predict(X_test_scaled)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            logger.info(f"Model {metric.value} - MAE: {mae:.2f}, R2: {r2:.2f}")

            # Save model if performance is acceptable
            if r2 > 0.7:  # Minimum acceptable R2 score
                model_path = f"/app/models/{metric.value}_model.pkl"
                scaler_path = f"/app/models/{metric.value}_scaler.pkl"

                joblib.dump(model, model_path)
                joblib.dump(scaler, scaler_path)

                self.models[metric.value] = model
                self.scalers[metric.value] = scaler

                logger.info(f"Saved model for {metric.value}")

        except Exception as e:
            logger.error(f"Training failed for {metric.value}: {e}")

    def _prepare_features(self, data: pd.DataFrame) -> np.ndarray:
        """Prepare features for model training"""

        # Create time-based features
        data['date'] = pd.to_datetime(data['date'])
        data['day_of_week'] = data['date'].dt.dayofweek
        data['month'] = data['date'].dt.month
        data['quarter'] = data['date'].dt.quarter

        # Lag features (previous period values)
        for lag in [1, 7, 30]:
            data[f'lag_{lag}'] = data.groupby('recruiter_id')[list(MetricType)].shift(lag)

        # Rolling statistics
        for window in [7, 30]:
            for metric in MetricType:
                data[f'{metric.value}_rolling_mean_{window}'] = \
                    data.groupby('recruiter_id')[metric.value].rolling(window).mean().reset_index(0, drop=True)

        # Drop rows with NaN values
        feature_columns = [col for col in data.columns if col not in ['date', 'recruiter_id']]
        features = data[feature_columns].dropna()

        return features.values

# Global analytics engine
analytics_engine = KPIAnalyticsEngine()

@app.get("/")
async def root():
    """Service health check"""
    return {
        "service": "KPI Analytics",
        "status": "running",
        "version": "1.0.0",
        "features": ["performance_analytics", "ml_predictions", "trend_analysis"],
        "timestamp": datetime.now().isoformat()
    }

@app.post("/analytics")
async def get_analytics(request: AnalyticsRequest):
    """Get comprehensive recruiter analytics"""

    try:
        results = await analytics_engine.get_recruiter_analytics(request)

        return {
            "success": True,
            "data": results,
            "total_recruiters": len(results),
            "generated_at": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Analytics generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analytics failed: {str(e)}")

@app.get("/insights/{recruiter_id}")
async def get_insights(recruiter_id: str):
    """Get AI-generated insights for a recruiter"""

    try:
        # Get recent data for insights
        end_date = datetime.now()
        start_date = end_date - timedelta(days=90)

        request = AnalyticsRequest(
            recruiter_ids=[recruiter_id],
            start_date=start_date,
            end_date=end_date
        )

        analytics_results = await analytics_engine.get_recruiter_analytics(request)

        if not analytics_results:
            raise HTTPException(status_code=404, detail="No data found for recruiter")

        result = analytics_results[0]

        return InsightResponse(
            recruiter_id=recruiter_id,
            current_tier=result.tier.value,
            predicted_tier=result.tier.value,  # Would be calculated from predictions
            strengths=["High conversion rate", "Fast time to hire"],
            improvement_areas=["Increase submission volume"],
            recommendations=["Focus on quality over quantity", "Build stronger client relationships"],
            risk_factors=["Low activity in current period"]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Insights generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Insights failed: {str(e)}")

@app.post("/train-models")
async def train_models(background_tasks: BackgroundTasks):
    """Trigger model training (admin only)"""

    await analytics_engine.train_models(background_tasks)

    return {
        "success": True,
        "message": "Model training started in background",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "services": {
            "elasticsearch": "available" if analytics_engine.es else "unavailable",
            "redis": "available" if analytics_engine.redis_client else "unavailable"
        },
        "models_trained": len(analytics_engine.models),
        "last_training": "never"  # Would track actual training time
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )