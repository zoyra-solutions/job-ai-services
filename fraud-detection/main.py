#!/usr/bin/env python3
"""
Advanced Fraud Detection System - ML-powered fraud prevention for recruitment platform
Uses multiple detection algorithms to identify suspicious activities and protect users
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
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib
import xgboost as xgb
from imblearn.over_sampling import SMOTE

# FastAPI
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import Middleware
from pydantic import BaseModel

# Anomaly detection
from pyod.models.knn import KNN
from pyod.models.iforest import IForest
from pyod.models.lof import LOF

# Configuration
class Config:
    MODEL_UPDATE_INTERVAL = 4 * 60 * 60  # 4 hours
    FRAUD_SCORE_THRESHOLD = 0.7
    MIN_SAMPLES_FOR_TRAINING = 1000
    ANOMALY_DETECTION_SENSITIVITY = 0.1

# Fraud detection models
class FraudType(Enum):
    FAKE_CANDIDATE = "fake_candidate"
    COMMISSION_FRAUD = "commission_fraud"
    IDENTITY_THEFT = "identity_theft"
    COLLUSION = "collusion"
    APPLICATION_SPAM = "application_spam"
    PAYMENT_FRAUD = "payment_fraud"

@dataclass
class FraudAlert:
    alert_id: str
    user_id: str
    fraud_type: FraudType
    confidence_score: float
    detected_at: datetime
    indicators: List[str]
    recommended_actions: List[str]
    status: str  # pending, confirmed, false_positive

@dataclass
class UserBehaviorProfile:
    user_id: str
    application_frequency: float
    commission_claims: float
    login_patterns: Dict[str, Any]
    device_fingerprints: List[str]
    ip_addresses: List[str]
    behavior_score: float

# Request/Response models
class FraudCheckRequest(BaseModel):
    user_id: str
    activity_type: str  # application_submission, commission_claim, login, etc.
    activity_data: Dict[str, Any]
    real_time_check: bool = True

class FraudCheckResponse(BaseModel):
    is_suspicious: bool
    fraud_score: float
    fraud_types: List[str]
    risk_level: str  # low, medium, high, critical
    recommendations: List[str]
    alert_generated: bool

class BulkFraudCheckRequest(BaseModel):
    activities: List[Dict[str, Any]]
    check_type: str = "batch"

class FraudTrainingRequest(BaseModel):
    include_external_data: bool = False
    training_period_days: int = 90
    model_types: List[str] = ["isolation_forest", "xgboost"]

# Initialize FastAPI app
app = FastAPI(
    title="Fraud Detection Service",
    description="ML-powered fraud detection and prevention system",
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
logger = logging.getClassName(__name__)

class FraudDetectionEngine:
    """Advanced fraud detection and prevention system"""

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.user_profiles = {}
        self.fraud_alerts = []

        # Initialize detection models
        self._init_fraud_models()

    def _init_fraud_models(self):
        """Initialize fraud detection models"""

        try:
            # Load pre-trained models if available
            model_dir = "/app/models"

            for fraud_type in FraudType:
                model_path = f"{model_dir}/{fraud_type.value}_model.pkl"
                scaler_path = f"{model_dir}/{fraud_type.value}_scaler.pkl"

                if os.path.exists(model_path) and os.path.exists(scaler_path):
                    self.models[fraud_type.value] = joblib.load(model_path)
                    self.scalers[fraud_type.value] = joblib.load(scaler_path)
                    logger.info(f"Loaded fraud detection model for {fraud_type.value}")

            logger.info("Fraud detection models initialized")

        except Exception as e:
            logger.error(f"Failed to initialize fraud models: {e}")

    async def check_fraud(self, request: FraudCheckRequest) -> FraudCheckResponse:
        """Perform comprehensive fraud check on user activity"""

        try:
            # Get user behavior profile
            user_profile = await self._get_or_create_user_profile(request.user_id)

            # Extract features from activity
            features = await self._extract_activity_features(request.activity_data, user_profile)

            # Run multiple fraud detection models
            fraud_scores = {}
            fraud_indicators = []

            for fraud_type in FraudType:
                score = await self._calculate_fraud_score(fraud_type, features, user_profile)
                fraud_scores[fraud_type.value] = score

                if score > Config.FRAUD_SCORE_THRESHOLD:
                    indicators.extend(self._get_fraud_indicators(fraud_type, score))

            # Calculate overall fraud score
            overall_score = max(fraud_scores.values()) if fraud_scores else 0.0

            # Determine risk level
            risk_level = self._determine_risk_level(overall_score)

            # Generate recommendations
            recommendations = self._generate_fraud_recommendations(fraud_scores, indicators)

            # Create alert if high risk
            alert_generated = False
            if overall_score > Config.FRAUD_SCORE_THRESHOLD:
                alert = await self._create_fraud_alert(request.user_id, fraud_scores, indicators)
                self.fraud_alerts.append(alert)
                alert_generated = True

            return FraudCheckResponse(
                is_suspicious=overall_score > Config.FRAUD_SCORE_THRESHOLD,
                fraud_score=overall_score,
                fraud_types=[ft for ft, score in fraud_scores.items() if score > Config.FRAUD_SCORE_THRESHOLD],
                risk_level=risk_level,
                recommendations=recommendations,
                alert_generated=alert_generated
            )

        except Exception as e:
            logger.error(f"Fraud check failed: {e}")
            raise HTTPException(status_code=500, detail=f"Fraud check failed: {str(e)}")

    async def _get_or_create_user_profile(self, user_id: str) -> UserBehaviorProfile:
        """Get or create user behavior profile"""

        if user_id in self.user_profiles:
            return self.user_profiles[user_id]

        # In real implementation, load from database
        # For now, create new profile
        profile = UserBehaviorProfile(
            user_id=user_id,
            application_frequency=0.0,
            commission_claims=0.0,
            login_patterns={},
            device_fingerprints=[],
            ip_addresses=[],
            behavior_score=0.5
        )

        self.user_profiles[user_id] = profile
        return profile

    async def _extract_activity_features(self, activity_data: Dict[str, Any], profile: UserBehaviorProfile) -> Dict[str, Any]:
        """Extract features from user activity for fraud detection"""

        features = {}

        # Temporal features
        current_time = datetime.now()
        features['hour_of_day'] = current_time.hour
        features['day_of_week'] = current_time.weekday()
        features['is_weekend'] = 1 if current_time.weekday() >= 5 else 0

        # Activity frequency features
        features['application_frequency'] = profile.application_frequency
        features['commission_frequency'] = profile.commission_claims

        # Device and network features
        features['device_count'] = len(profile.device_fingerprints)
        features['ip_count'] = len(profile.ip_addresses)
        features['new_device'] = 1 if activity_data.get('device_fingerprint') not in profile.device_fingerprints else 0
        features['new_ip'] = 1 if activity_data.get('ip_address') not in profile.ip_addresses else 0

        # Behavioral features
        features['unusual_time'] = 1 if current_time.hour < 6 or current_time.hour > 22 else 0
        features['rapid_submissions'] = activity_data.get('submission_rate', 0)
        features['copy_paste_detected'] = activity_data.get('copy_paste_score', 0)

        # Content-based features
        features['incomplete_data'] = activity_data.get('completion_score', 1.0)
        features['suspicious_patterns'] = activity_data.get('pattern_score', 0)

        return features

    async def _calculate_fraud_score(self, fraud_type: FraudType, features: Dict[str, Any], profile: UserBehaviorProfile) -> float:
        """Calculate fraud score for specific fraud type"""

        try:
            # Get model for this fraud type
            model = self.models.get(fraud_type.value)
            scaler = self.scalers.get(fraud_type.value)

            if model is None or scaler is None:
                # Use rule-based scoring if no model available
                return await self._rule_based_fraud_score(fraud_type, features, profile)

            # Prepare features for model
            feature_vector = self._prepare_feature_vector(features, fraud_type)

            # Scale features
            scaled_features = scaler.transform([feature_vector])

            # Predict fraud probability
            fraud_probability = model.predict_proba(scaled_features)[0][1]

            return float(fraud_probability)

        except Exception as e:
            logger.error(f"Fraud score calculation failed for {fraud_type.value}: {e}")
            return 0.0

    async def _rule_based_fraud_score(self, fraud_type: FraudType, features: Dict[str, Any], profile: UserBehaviorProfile) -> float:
        """Rule-based fraud scoring when ML model is not available"""

        score = 0.0

        if fraud_type == FraudType.FAKE_CANDIDATE:
            # Check for suspicious candidate patterns
            if features.get('incomplete_data', 0) > 0.3:
                score += 0.3
            if features.get('copy_paste_detected', 0) > 0.7:
                score += 0.4
            if features.get('new_device', 0) == 1 and features.get('new_ip', 0) == 1:
                score += 0.2

        elif fraud_type == FraudType.COMMISSION_FRAUD:
            # Check for suspicious commission patterns
            if features.get('rapid_submissions', 0) > 5:
                score += 0.5
            if features.get('unusual_time', 0) == 1:
                score += 0.2
            if profile.commission_claims > 10:  # Too many claims
                score += 0.3

        elif fraud_type == FraudType.APPLICATION_SPAM:
            # Check for spam patterns
            if features.get('submission_rate', 0) > 10:
                score += 0.6
            if features.get('device_count', 0) > 5:
                score += 0.3

        return min(score, 1.0)

    def _prepare_feature_vector(self, features: Dict[str, Any], fraud_type: FraudType) -> List[float]:
        """Prepare feature vector for ML model"""

        # Define feature order for each fraud type
        feature_orders = {
            FraudType.FAKE_CANDIDATE.value: [
                'application_frequency', 'device_count', 'ip_count', 'new_device',
                'incomplete_data', 'copy_paste_detected', 'hour_of_day', 'day_of_week'
            ],
            FraudType.COMMISSION_FRAUD.value: [
                'commission_frequency', 'rapid_submissions', 'unusual_time',
                'device_count', 'ip_count', 'hour_of_day'
            ],
            FraudType.APPLICATION_SPAM.value: [
                'submission_rate', 'device_count', 'ip_count', 'new_device',
                'hour_of_day', 'day_of_week', 'is_weekend'
            ]
        }

        feature_order = feature_orders.get(fraud_type.value, list(features.keys()))
        return [features.get(feature, 0.0) for feature in feature_order]

    def _get_fraud_indicators(self, fraud_type: FraudType, score: float) -> List[str]:
        """Get specific indicators for fraud type"""

        indicators = []

        if fraud_type == FraudType.FAKE_CANDIDATE:
            indicators.extend([
                "Incomplete candidate information",
                "High copy-paste detection score",
                "Unusual submission patterns",
                "New device/IP combination"
            ])
        elif fraud_type == FraudType.COMMISSION_FRAUD:
            indicators.extend([
                "Rapid commission claims",
                "Unusual timing of claims",
                "Multiple claims for same candidate",
                "Inconsistent claim patterns"
            ])
        elif fraud_type == FraudType.APPLICATION_SPAM:
            indicators.extend([
                "High submission frequency",
                "Multiple devices used",
                "Automated submission patterns",
                "Low-quality applications"
            ])

        return indicators

    def _determine_risk_level(self, fraud_score: float) -> str:
        """Determine risk level based on fraud score"""

        if fraud_score >= 0.9:
            return "critical"
        elif fraud_score >= 0.7:
            return "high"
        elif fraud_score >= 0.5:
            return "medium"
        else:
            return "low"

    def _generate_fraud_recommendations(self, fraud_scores: Dict[str, float], indicators: List[str]) -> List[str]:
        """Generate recommendations for handling potential fraud"""

        recommendations = []

        high_risk_types = [ft for ft, score in fraud_scores.items() if score > Config.FRAUD_SCORE_THRESHOLD]

        if high_risk_types:
            recommendations.append("Require additional verification for this user")

            if FraudType.FAKE_CANDIDATE.value in high_risk_types:
                recommendations.extend([
                    "Manually review candidate documents",
                    "Verify candidate contact information",
                    "Check for duplicate candidate profiles"
                ])

            if FraudType.COMMISSION_FRAUD.value in high_risk_types:
                recommendations.extend([
                    "Require proof of candidate employment",
                    "Implement staged commission payments",
                    "Monitor recruiter performance closely"
                ])

            if FraudType.APPLICATION_SPAM.value in high_risk_types:
                recommendations.extend([
                    "Implement CAPTCHA for submissions",
                    "Add rate limiting for this user",
                    "Require manual approval for bulk submissions"
                ])

        return recommendations

    async def _create_fraud_alert(self, user_id: str, fraud_scores: Dict[str, float], indicators: List[str]) -> FraudAlert:
        """Create fraud alert for suspicious activity"""

        # Determine primary fraud type
        primary_fraud_type = max(fraud_scores, key=fraud_scores.get)
        primary_score = fraud_scores[primary_fraud_type]

        alert = FraudAlert(
            alert_id=f"alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{user_id}",
            user_id=user_id,
            fraud_type=FraudType(primary_fraud_type),
            confidence_score=primary_score,
            detected_at=datetime.now(),
            indicators=indicators,
            recommended_actions=self._generate_fraud_recommendations(fraud_scores, indicators),
            status="pending"
        )

        return alert

    async def train_fraud_models(self, background_tasks: BackgroundTasks):
        """Train fraud detection models with latest data"""

        background_tasks.add_task(self._train_fraud_models_background)

    async def _train_fraud_models_background(self):
        """Background task for fraud model training"""

        logger.info("Starting fraud model training...")

        try:
            # Get training data
            training_data = await self._get_fraud_training_data()

            if len(training_data) < Config.MIN_SAMPLES_FOR_TRAINING:
                logger.warning("Insufficient data for fraud model training")
                return

            # Train models for each fraud type
            for fraud_type in FraudType:
                await self._train_fraud_model(fraud_type, training_data)

            logger.info("Fraud model training completed")

        except Exception as e:
            logger.error(f"Fraud model training failed: {e}")

    async def _get_fraud_training_data(self) -> pd.DataFrame:
        """Get historical data for fraud model training"""

        # In real implementation, this would query database for labeled fraud data
        # For now, generate synthetic training data

        data = []

        # Generate normal user behavior data
        for i in range(900):  # 900 normal samples
            data.append({
                'user_id': f'user_{i}',
                'application_frequency': np.random.uniform(0.1, 2.0),
                'commission_claims': np.random.uniform(0, 5),
                'device_count': np.random.randint(1, 3),
                'ip_count': np.random.randint(1, 4),
                'unusual_time': np.random.choice([0, 1], p=[0.9, 0.1]),
                'submission_rate': np.random.uniform(0, 3),
                'is_fraud': 0
            })

        # Generate fraudulent behavior data
        for i in range(100):  # 100 fraud samples
            data.append({
                'user_id': f'fraud_user_{i}',
                'application_frequency': np.random.uniform(5, 20),
                'commission_claims': np.random.uniform(10, 50),
                'device_count': np.random.randint(5, 15),
                'ip_count': np.random.randint(8, 25),
                'unusual_time': np.random.choice([0, 1], p=[0.2, 0.8]),
                'submission_rate': np.random.uniform(15, 100),
                'is_fraud': 1
            })

        return pd.DataFrame(data)

    async def _train_fraud_model(self, fraud_type: FraudType, data: pd.DataFrame):
        """Train fraud detection model for specific fraud type"""

        try:
            # Prepare features and labels
            feature_cols = [
                'application_frequency', 'commission_claims', 'device_count',
                'ip_count', 'unusual_time', 'submission_rate'
            ]

            X = data[feature_cols]
            y = data['is_fraud']

            # Handle class imbalance
            if y.sum() > 0:  # Only if we have fraud samples
                smote = SMOTE(random_state=42)
                X_resampled, y_resampled = smote.fit_resample(X, y)
            else:
                X_resampled, y_resampled = X, y

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_resampled, y_resampled, test_size=0.2, random_state=42
            )

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train XGBoost model for fraud detection
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=10,  # Handle class imbalance
                random_state=42
            )

            model.fit(X_train_scaled, y_train)

            # Evaluate model
            y_pred = model.predict(X_test_scaled)
            report = classification_report(y_test, y_pred)

            logger.info(f"Fraud model {fraud_type.value} trained successfully")
            logger.info(f"Classification report:\n{report}")

            # Save model if performance is acceptable
            if len(set(y_test)) > 1:  # Need both classes for evaluation
                model_path = f"/app/models/{fraud_type.value}_model.pkl"
                scaler_path = f"/app/models/{fraud_type.value}_scaler.pkl"

                joblib.dump(model, model_path)
                joblib.dump(scaler, scaler_path)

                self.models[fraud_type.value] = model
                self.scalers[fraud_type.value] = scaler

                logger.info(f"Saved fraud detection model for {fraud_type.value}")

        except Exception as e:
            logger.error(f"Fraud model training failed for {fraud_type.value}: {e}")

    async def get_fraud_alerts(self, user_id: Optional[str] = None) -> List[FraudAlert]:
        """Get fraud alerts, optionally filtered by user"""

        if user_id:
            return [alert for alert in self.fraud_alerts if alert.user_id == user_id]
        else:
            return self.fraud_alerts

    async def resolve_fraud_alert(self, alert_id: str, resolution: str, resolved_by: str):
        """Resolve fraud alert with outcome"""

        alert = next((a for a in self.fraud_alerts if a.alert_id == alert_id), None)

        if alert:
            alert.status = resolution
            alert.resolved_by = resolved_by
            alert.resolved_at = datetime.now()

            # Update user profile based on resolution
            if resolution == "confirmed":
                await self._handle_confirmed_fraud(alert)
            elif resolution == "false_positive":
                await self._handle_false_positive(alert)

            logger.info(f"Fraud alert {alert_id} resolved as {resolution}")

    async def _handle_confirmed_fraud(self, alert: FraudAlert):
        """Handle confirmed fraud case"""

        # In real implementation:
        # 1. Block or suspend user account
        # 2. Reverse fraudulent transactions
        # 3. Notify affected parties
        # 4. Update fraud detection models

        logger.warning(f"Confirmed fraud case: {alert.alert_id} for user {alert.user_id}")

    async def _handle_false_positive(self, alert: FraudAlert):
        """Handle false positive fraud alert"""

        # In real implementation:
        # 1. Update user behavior profile
        # 2. Retrain models with this feedback
        # 3. Adjust detection thresholds

        logger.info(f"False positive resolved: {alert.alert_id} for user {alert.user_id}")

    async def get_fraud_statistics(self) -> Dict[str, Any]:
        """Get fraud detection statistics"""

        total_alerts = len(self.fraud_alerts)
        confirmed_fraud = len([a for a in self.fraud_alerts if a.status == "confirmed"])
        false_positives = len([a for a in self.fraud_alerts if a.status == "false_positive"])

        return {
            "total_alerts": total_alerts,
            "confirmed_fraud": confirmed_fraud,
            "false_positives": false_positives,
            "accuracy_rate": (confirmed_fraud + false_positives) / total_alerts if total_alerts > 0 else 0,
            "fraud_rate": confirmed_fraud / total_alerts if total_alerts > 0 else 0,
            "models_trained": len(self.models),
            "last_updated": datetime.now().isoformat()
        }

# Global fraud detection engine
fraud_engine = FraudDetectionEngine()

@app.get("/")
async def root():
    """Service health check"""
    return {
        "service": "Fraud Detection",
        "status": "running",
        "version": "1.0.0",
        "features": ["real_time_detection", "ml_models", "behavior_analysis"],
        "models_trained": len(fraud_engine.models),
        "total_alerts": len(fraud_engine.fraud_alerts),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/check", response_model=FraudCheckResponse)
async def check_fraud_endpoint(request: FraudCheckRequest):
    """Check activity for potential fraud"""

    try:
        result = await fraud_engine.check_fraud(request)
        return result

    except Exception as e:
        logger.error(f"Fraud check request failed: {e}")
        raise HTTPException(status_code=500, detail=f"Fraud check failed: {str(e)}")

@app.post("/check/bulk")
async def bulk_fraud_check(request: BulkFraudCheckRequest):
    """Perform fraud check on multiple activities"""

    try:
        results = []

        for activity in request.activities:
            check_request = FraudCheckRequest(
                user_id=activity['user_id'],
                activity_type=activity['activity_type'],
                activity_data=activity['activity_data']
            )

            result = await fraud_engine.check_fraud(check_request)
            results.append({
                "user_id": activity['user_id'],
                "activity_type": activity['activity_type'],
                "is_suspicious": result.is_suspicious,
                "fraud_score": result.fraud_score,
                "risk_level": result.risk_level
            })

        return {
            "total_activities": len(request.activities),
            "suspicious_activities": len([r for r in results if r['is_suspicious']]),
            "results": results
        }

    except Exception as e:
        logger.error(f"Bulk fraud check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Bulk fraud check failed: {str(e)}")

@app.get("/alerts/{user_id}")
async def get_fraud_alerts(user_id: str):
    """Get fraud alerts for specific user"""

    try:
        alerts = await fraud_engine.get_fraud_alerts(user_id)
        return {"alerts": alerts}

    except Exception as e:
        logger.error(f"Get fraud alerts failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get fraud alerts: {str(e)}")

@app.post("/alerts/{alert_id}/resolve")
async def resolve_fraud_alert(alert_id: str, resolution: str, resolved_by: str):
    """Resolve fraud alert"""

    try:
        await fraud_engine.resolve_fraud_alert(alert_id, resolution, resolved_by)
        return {"success": True, "message": f"Alert {alert_id} resolved as {resolution}"}

    except Exception as e:
        logger.error(f"Resolve fraud alert failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to resolve fraud alert: {str(e)}")

@app.get("/statistics")
async def get_fraud_statistics():
    """Get fraud detection statistics"""

    try:
        stats = await fraud_engine.get_fraud_statistics()
        return stats

    except Exception as e:
        logger.error(f"Get fraud statistics failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get fraud statistics: {str(e)}")

@app.post("/train-models")
async def train_fraud_models(background_tasks: BackgroundTasks):
    """Train fraud detection models (admin function)"""

    await fraud_engine.train_fraud_models(background_tasks)

    return {
        "success": True,
        "message": "Fraud model training started in background",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "models_trained": len(fraud_engine.models),
        "total_alerts": len(fraud_engine.fraud_alerts),
        "user_profiles": len(fraud_engine.user_profiles)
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