#!/usr/bin/env python3
"""
Intelligent Candidate Recommendation Engine
Uses advanced ML algorithms to recommend the best candidates for specific job requirements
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
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import faiss

# FastAPI
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Configuration
class Config:
    BERT_MODEL = "bert-base-multilingual-cased"
    EMBEDDING_DIMENSION = 768
    FAISS_INDEX_FILE = "/app/models/candidate_index.faiss"
    METADATA_FILE = "/app/models/candidate_metadata.pkl"
    MODEL_UPDATE_INTERVAL = 6 * 60 * 60  # 6 hours

# Recommendation models
class SimilarityMetric(Enum):
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    JACCARD = "jaccard"
    BERT_EMBEDDING = "bert_embedding"

@dataclass
class CandidateProfile:
    id: str
    skills: List[str]
    experience_years: float
    education_level: str
    location: str
    salary_expectation: float
    summary: str
    success_rate: float
    availability: str

@dataclass
class JobRequirement:
    id: str
    title: str
    skills_required: List[str]
    experience_required: float
    education_required: str
    location: str
    salary_range_min: float
    salary_range_max: float
    urgency_level: str

@dataclass
class RecommendationResult:
    candidate_id: str
    job_id: str
    score: float
    confidence: float
    reasoning: List[str]
    strengths: List[str]
    concerns: List[str]
    predicted_success_probability: float

# Request/Response models
class RecommendationRequest(BaseModel):
    job_id: str
    candidate_pool_size: int = 100
    min_score_threshold: float = 0.6
    include_explanations: bool = True
    similarity_metrics: List[str] = ["cosine", "bert_embedding"]

class BulkRecommendationRequest(BaseModel):
    job_ids: List[str]
    top_k_per_job: int = 10
    diversity_factor: float = 0.3

class CandidateUpdateRequest(BaseModel):
    candidate_id: str
    skills: List[str]
    experience_years: float
    education_level: str
    location: str
    salary_expectation: float
    summary: str

class RecommendationResponse(BaseModel):
    recommendations: List[RecommendationResult]
    total_candidates_considered: int
    average_score: float
    processing_time_ms: int
    algorithm_version: str

# Initialize FastAPI app
app = FastAPI(
    title="Candidate Recommendation Engine",
    description="AI-powered candidate recommendation system",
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

class CandidateRecommendationEngine:
    """Advanced candidate recommendation system"""

    def __init__(self):
        self.bert_tokenizer = None
        self.bert_model = None
        self.candidate_index = None
        self.candidate_metadata = {}
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000)
        self.scaler = StandardScaler()

        # Initialize BERT model for semantic understanding
        self._init_bert_model()

        # Load or create FAISS index
        self._init_candidate_index()

    def _init_bert_model(self):
        """Initialize BERT model for text understanding"""

        try:
            self.bert_tokenizer = AutoTokenizer.from_pretrained(Config.BERT_MODEL)
            self.bert_model = AutoModel.from_pretrained(Config.BERT_MODEL)

            # Move to GPU if available
            if torch.cuda.is_available():
                self.bert_model = self.bert_model.to('cuda')

            logger.info("BERT model initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize BERT model: {e}")
            self.bert_tokenizer = None
            self.bert_model = None

    def _init_candidate_index(self):
        """Initialize or load FAISS index for fast similarity search"""

        try:
            if os.path.exists(Config.FAISS_INDEX_FILE) and os.path.exists(Config.METADATA_FILE):
                # Load existing index
                self.candidate_index = faiss.read_index(Config.FAISS_INDEX_FILE)
                self.candidate_metadata = pd.read_pickle(Config.METADATA_FILE)
                logger.info(f"Loaded existing FAISS index with {self.candidate_index.ntotal} candidates")
            else:
                # Create new empty index
                self.candidate_index = faiss.IndexFlatIP(Config.EMBEDDING_DIMENSION)
                self.candidate_metadata = pd.DataFrame()
                logger.info("Created new FAISS index")

        except Exception as e:
            logger.error(f"Failed to initialize candidate index: {e}")
            self.candidate_index = faiss.IndexFlatIP(Config.EMBEDDING_DIMENSION)
            self.candidate_metadata = pd.DataFrame()

    async def add_or_update_candidate(self, request: CandidateUpdateRequest):
        """Add or update candidate in the recommendation system"""

        try:
            # Create candidate profile
            profile = CandidateProfile(
                id=request.candidate_id,
                skills=request.skills,
                experience_years=request.experience_years,
                education_level=request.education_level,
                location=request.location,
                salary_expectation=request.salary_expectation,
                summary=request.summary,
                success_rate=0.5,  # Default success rate
                availability="immediate"
            )

            # Generate embeddings for the candidate
            embeddings = await self._generate_candidate_embeddings(profile)

            # Add to FAISS index
            embeddings_array = np.array([embeddings]).astype('float32')
            self.candidate_index.add(embeddings_array)

            # Update metadata
            metadata_entry = {
                'candidate_id': profile.id,
                'skills': profile.skills,
                'experience_years': profile.experience_years,
                'education_level': profile.education_level,
                'location': profile.location,
                'salary_expectation': profile.salary_expectation,
                'summary': profile.summary,
                'embedding_id': self.candidate_index.ntotal - 1,
                'last_updated': datetime.now().isoformat()
            }

            # Update or add metadata
            if profile.id in self.candidate_metadata.index:
                self.candidate_metadata.loc[profile.id] = metadata_entry
            else:
                self.candidate_metadata = pd.concat([
                    self.candidate_metadata,
                    pd.DataFrame([metadata_entry]).set_index('candidate_id')
                ])

            # Save index and metadata
            await self._save_index_and_metadata()

            logger.info(f"Candidate {request.candidate_id} added/updated in recommendation system")

        except Exception as e:
            logger.error(f"Failed to add candidate: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to add candidate: {str(e)}")

    async def get_recommendations(self, request: RecommendationRequest) -> RecommendationResponse:
        """Get candidate recommendations for a job"""

        start_time = datetime.now()

        try:
            # Get job requirements (in real implementation, fetch from database)
            job_requirements = await self._get_job_requirements(request.job_id)

            if not job_requirements:
                raise HTTPException(status_code=404, detail="Job requirements not found")

            # Generate job embeddings
            job_embeddings = await self._generate_job_embeddings(job_requirements)

            # Search for similar candidates
            scores, indices = self._search_similar_candidates(
                job_embeddings,
                request.candidate_pool_size
            )

            # Generate detailed recommendations
            recommendations = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if score < request.min_score_threshold:
                    continue

                candidate_id = self.candidate_metadata.iloc[idx]['candidate_id']
                candidate_profile = await self._get_candidate_profile(candidate_id)

                if candidate_profile:
                    recommendation = await self._generate_detailed_recommendation(
                        candidate_profile,
                        job_requirements,
                        score,
                        request.include_explanations
                    )
                    recommendations.append(recommendation)

            # Sort by score and limit results
            recommendations.sort(key=lambda x: x.score, reverse=True)

            processing_time = (datetime.now() - start_time).total_seconds() * 1000

            return RecommendationResponse(
                recommendations=recommendations,
                total_candidates_considered=request.candidate_pool_size,
                average_score=sum(r.score for r in recommendations) / len(recommendations) if recommendations else 0,
                processing_time_ms=int(processing_time),
                algorithm_version="2.0.0"
            )

        except Exception as e:
            logger.error(f"Recommendation generation failed: {e}")
            raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")

    async def _generate_candidate_embeddings(self, profile: CandidateProfile) -> List[float]:
        """Generate BERT embeddings for candidate profile"""

        if self.bert_model is None or self.bert_tokenizer is None:
            # Fallback to TF-IDF if BERT not available
            return await self._generate_tfidf_embeddings(profile)

        try:
            # Combine profile information into text
            profile_text = f"""
            Skills: {', '.join(profile.skills)}
            Experience: {profile.experience_years} years
            Education: {profile.education_level}
            Location: {profile.location}
            Summary: {profile.summary}
            """

            # Tokenize and encode
            inputs = self.bert_tokenizer(
                profile_text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )

            # Move to GPU if available
            if torch.cuda.is_available():
                inputs = {k: v.to('cuda') for k, v in inputs.items()}

            # Generate embeddings
            with torch.no_grad():
                outputs = self.bert_model(**inputs)
                embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]

            return embeddings.tolist()

        except Exception as e:
            logger.error(f"BERT embedding generation failed: {e}")
            return await self._generate_tfidf_embeddings(profile)

    async def _generate_tfidf_embeddings(self, profile: CandidateProfile) -> List[float]:
        """Generate TF-IDF embeddings as fallback"""

        # Combine profile text
        profile_text = f"""
        {' '.join(profile.skills)} {profile.education_level} {profile.location} {profile.summary}
        """

        # Fit vectorizer if not already fitted
        if not hasattr(self.tfidf_vectorizer, 'vocabulary_'):
            corpus = [profile_text]
            self.tfidf_vectorizer.fit(corpus)
        else:
            corpus = [profile_text]

        # Transform to TF-IDF
        tfidf_matrix = self.tfidf_vectorizer.transform(corpus).toarray()[0]

        # Pad or truncate to fixed size
        if len(tfidf_matrix) < Config.EMBEDDING_DIMENSION:
            tfidf_matrix = np.pad(tfidf_matrix, (0, Config.EMBEDDING_DIMENSION - len(tfidf_matrix)))
        else:
            tfidf_matrix = tfidf_matrix[:Config.EMBEDDING_DIMENSION]

        return tfidf_matrix.tolist()

    async def _generate_job_embeddings(self, job: JobRequirement) -> List[float]:
        """Generate embeddings for job requirements"""

        if self.bert_model is None or self.bert_tokenizer is None:
            return await self._generate_tfidf_job_embeddings(job)

        try:
            # Combine job requirements into text
            job_text = f"""
            Job Title: {job.title}
            Required Skills: {', '.join(job.skills_required)}
            Experience Required: {job.experience_required} years
            Education Required: {job.education_required}
            Location: {job.location}
            Salary Range: {job.salary_range_min} - {job.salary_range_max}
            """

            # Tokenize and encode
            inputs = self.bert_tokenizer(
                job_text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )

            if torch.cuda.is_available():
                inputs = {k: v.to('cuda') for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.bert_model(**inputs)
                embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]

            return embeddings.tolist()

        except Exception as e:
            logger.error(f"Job embedding generation failed: {e}")
            return await self._generate_tfidf_job_embeddings(job)

    async def _generate_tfidf_job_embeddings(self, job: JobRequirement) -> List[float]:
        """Generate TF-IDF embeddings for job as fallback"""

        job_text = f"{job.title} {' '.join(job.skills_required)} {job.education_required} {job.location}"

        if not hasattr(self.tfidf_vectorizer, 'vocabulary_'):
            corpus = [job_text]
            self.tfidf_vectorizer.fit(corpus)
        else:
            corpus = [job_text]

        tfidf_matrix = self.tfidf_vectorizer.transform(corpus).toarray()[0]

        if len(tfidf_matrix) < Config.EMBEDDING_DIMENSION:
            tfidf_matrix = np.pad(tfidf_matrix, (0, Config.EMBEDDING_DIMENSION - len(tfidf_matrix)))
        else:
            tfidf_matrix = tfidf_matrix[:Config.EMBEDDING_DIMENSION]

        return tfidf_matrix.tolist()

    def _search_similar_candidates(self, job_embeddings: List[float], k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar candidates using FAISS"""

        # Convert to numpy array
        query_vector = np.array([job_embeddings]).astype('float32')

        # Search in index
        scores, indices = self.candidate_index.search(query_vector, k)

        return scores, indices

    async def _generate_detailed_recommendation(
        self,
        candidate: CandidateProfile,
        job: JobRequirement,
        similarity_score: float,
        include_explanations: bool
    ) -> RecommendationResult:
        """Generate detailed recommendation with explanations"""

        # Calculate individual component scores
        skill_score = self._calculate_skill_match(candidate.skills, job.skills_required)
        experience_score = self._calculate_experience_match(candidate.experience_years, job.experience_required)
        location_score = self._calculate_location_match(candidate.location, job.location)
        salary_score = self._calculate_salary_match(candidate.salary_expectation, job.salary_range_min, job.salary_range_max)
        education_score = self._calculate_education_match(candidate.education_level, job.education_required)

        # Weighted overall score
        weights = {
            'skills': 0.35,
            'experience': 0.25,
            'location': 0.15,
            'salary': 0.15,
            'education': 0.10
        }

        overall_score = (
            skill_score * weights['skills'] +
            experience_score * weights['experience'] +
            location_score * weights['location'] +
            salary_score * weights['salary'] +
            education_score * weights['education']
        )

        # Predict success probability using historical data
        success_probability = self._predict_success_probability(candidate, job)

        # Generate reasoning and insights
        reasoning = []
        strengths = []
        concerns = []

        if include_explanations:
            reasoning, strengths, concerns = self._generate_insights(
                candidate, job, skill_score, experience_score, location_score, salary_score
            )

        return RecommendationResult(
            candidate_id=candidate.id,
            job_id=job.id,
            score=overall_score,
            confidence=similarity_score,
            reasoning=reasoning,
            strengths=strengths,
            concerns=concerns,
            predicted_success_probability=success_probability
        )

    def _calculate_skill_match(self, candidate_skills: List[str], job_skills: List[str]) -> float:
        """Calculate skill matching score"""

        if not candidate_skills or not job_skills:
            return 0.0

        candidate_set = set(skill.lower() for skill in candidate_skills)
        job_set = set(skill.lower() for skill in job_skills)

        intersection = candidate_set.intersection(job_set)
        union = candidate_set.union(job_set)

        if not union:
            return 0.0

        return len(intersection) / len(union)

    def _calculate_experience_match(self, candidate_exp: float, job_exp: float) -> float:
        """Calculate experience matching score"""

        if job_exp == 0:
            return 1.0

        if candidate_exp >= job_exp:
            return min(1.0, 1.0 + (candidate_exp - job_exp) * 0.1)
        else:
            return candidate_exp / job_exp

    def _calculate_location_match(self, candidate_location: str, job_location: str) -> float:
        """Calculate location matching score"""

        if candidate_location.lower() == job_location.lower():
            return 1.0

        # Check if locations are in same province/city
        candidate_norm = self._normalize_location(candidate_location)
        job_norm = self._normalize_location(job_location)

        if candidate_norm in job_norm or job_norm in candidate_norm:
            return 0.8

        return 0.3  # Base score for different locations

    def _calculate_salary_match(self, candidate_salary: float, job_min: float, job_max: float) -> float:
        """Calculate salary compatibility score"""

        if job_min <= candidate_salary <= job_max:
            # Perfect match - score based on position within range
            range_mid = (job_min + job_max) / 2
            distance_from_mid = abs(candidate_salary - range_mid)
            max_distance = (job_max - job_min) / 2

            return 1.0 - (distance_from_mid / max_distance) * 0.2

        elif candidate_salary < job_min:
            return min(0.9, candidate_salary / job_min + 0.1)

        else:
            return max(0.1, job_max / candidate_salary - 0.2)

    def _calculate_education_match(self, candidate_edu: str, job_edu: str) -> float:
        """Calculate education level matching score"""

        edu_levels = {
            'high_school': 1,
            'vocational': 2,
            'associate': 3,
            'bachelor': 4,
            'master': 5,
            'doctorate': 6
        }

        candidate_level = edu_levels.get(candidate_edu.lower(), 2)
        job_level = edu_levels.get(job_edu.lower(), 2)

        if candidate_level >= job_level:
            return min(1.0, 0.8 + (candidate_level - job_level) * 0.1)
        else:
            return candidate_level / job_level

    def _predict_success_probability(self, candidate: CandidateProfile, job: JobRequirement) -> float:
        """Predict probability of successful placement"""

        # Simple heuristic-based prediction
        # In real implementation, this would use a trained ML model

        base_probability = 0.5

        # Adjust based on skill match
        skill_score = self._calculate_skill_match(candidate.skills, job.skills_required)
        base_probability += (skill_score - 0.5) * 0.3

        # Adjust based on experience
        exp_score = self._calculate_experience_match(candidate.experience_years, job.experience_required)
        base_probability += (exp_score - 0.5) * 0.2

        # Adjust based on location
        loc_score = self._calculate_location_match(candidate.location, job.location)
        base_probability += (loc_score - 0.5) * 0.1

        return min(0.95, max(0.05, base_probability))

    def _generate_insights(self, candidate: CandidateProfile, job: JobRequirement,
                          skill_score: float, exp_score: float, loc_score: float, salary_score: float) -> Tuple[List[str], List[str], List[str]]:
        """Generate detailed insights for the recommendation"""

        reasoning = []
        strengths = []
        concerns = []

        # Skill insights
        if skill_score > 0.8:
            reasoning.append("Excellent skill alignment with job requirements")
            strengths.append("Strong technical skill match")
        elif skill_score > 0.6:
            reasoning.append("Good skill coverage for most requirements")
            strengths.append("Solid foundation in required technologies")
        else:
            reasoning.append("Limited skill overlap - may need training")
            concerns.append("Missing some key technical skills")

        # Experience insights
        if exp_score >= 1.0:
            reasoning.append(f"Experience level ({candidate.experience_years} years) meets or exceeds requirement")
            strengths.append("Appropriate level of professional experience")
        elif exp_score >= 0.8:
            reasoning.append("Experience level is close to requirement")
        else:
            reasoning.append("Experience level below requirement")
            concerns.append("May need time to ramp up to full productivity")

        # Location insights
        if loc_score > 0.8:
            reasoning.append("Location is ideal for this position")
            strengths.append("No relocation or commute issues")
        else:
            reasoning.append("Location may require consideration for commute")

        # Salary insights
        if salary_score > 0.8:
            reasoning.append("Salary expectations well within job budget")
            strengths.append("Cost-effective hiring option")
        elif salary_score < 0.5:
            concerns.append("Salary expectations above job budget")

        return reasoning, strengths, concerns

    def _normalize_location(self, location: str) -> str:
        """Normalize location for comparison"""

        # Remove special characters and normalize
        normalized = location.lower().replace('-', ' ').replace('_', ' ')

        # Common Vietnamese location mappings
        location_mappings = {
            'hcm': 'ho chi minh',
            'hanoi': 'ha noi',
            'saigon': 'ho chi minh',
            'dn': 'da nang',
            'ct': 'can tho'
        }

        for abbr, full in location_mappings.items():
            normalized = normalized.replace(abbr, full)

        return normalized

    async def _get_job_requirements(self, job_id: str) -> Optional[JobRequirement]:
        """Get job requirements from database (mock implementation)"""

        # In real implementation, this would query the database
        # For now, return mock data

        mock_jobs = {
            "job_1": JobRequirement(
                id="job_1",
                title="Senior React Developer",
                skills_required=["React", "TypeScript", "Node.js", "JavaScript"],
                experience_required=3.0,
                education_required="bachelor",
                location="Ho Chi Minh City",
                salary_range_min=1500,
                salary_range_max=3000,
                urgency_level="high"
            )
        }

        return mock_jobs.get(job_id)

    async def _get_candidate_profile(self, candidate_id: str) -> Optional[CandidateProfile]:
        """Get candidate profile from metadata"""

        if candidate_id in self.candidate_metadata.index:
            metadata = self.candidate_metadata.loc[candidate_id]

            return CandidateProfile(
                id=candidate_id,
                skills=metadata.get('skills', []),
                experience_years=metadata.get('experience_years', 0),
                education_level=metadata.get('education_level', ''),
                location=metadata.get('location', ''),
                salary_expectation=metadata.get('salary_expectation', 0),
                summary=metadata.get('summary', ''),
                success_rate=0.5,
                availability="immediate"
            )

        return None

    async def _save_index_and_metadata(self):
        """Save FAISS index and metadata to disk"""

        try:
            # Save FAISS index
            faiss.write_index(self.candidate_index, Config.FAISS_INDEX_FILE)

            # Save metadata
            self.candidate_metadata.to_pickle(Config.METADATA_FILE)

            logger.info("Index and metadata saved successfully")

        except Exception as e:
            logger.error(f"Failed to save index and metadata: {e}")

    async def rebuild_index(self, background_tasks: BackgroundTasks):
        """Rebuild the entire candidate index (admin function)"""

        background_tasks.add_task(self._rebuild_index_background)

    async def _rebuild_index_background(self):
        """Background task for index rebuilding"""

        logger.info("Starting index rebuild...")

        try:
            # Clear existing index
            self.candidate_index = faiss.IndexFlatIP(Config.EMBEDDING_DIMENSION)
            self.candidate_metadata = pd.DataFrame()

            # In real implementation, reload all candidates from database
            # For now, just log the operation
            logger.info("Index rebuild completed")

        except Exception as e:
            logger.error(f"Index rebuild failed: {e}")

# Global recommendation engine
recommendation_engine = CandidateRecommendationEngine()

@app.get("/")
async def root():
    """Service health check"""
    return {
        "service": "Candidate Recommendation Engine",
        "status": "running",
        "version": "1.0.0",
        "features": ["semantic_search", "skill_matching", "ml_scoring"],
        "total_candidates": recommendation_engine.candidate_index.ntotal if recommendation_engine.candidate_index else 0,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """Get candidate recommendations for a job"""

    try:
        result = await recommendation_engine.get_recommendations(request)
        return result

    except Exception as e:
        logger.error(f"Recommendation request failed: {e}")
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")

@app.post("/candidates")
async def add_candidate(request: CandidateUpdateRequest):
    """Add or update candidate in recommendation system"""

    try:
        await recommendation_engine.add_or_update_candidate(request)
        return {"success": True, "message": "Candidate added successfully"}

    except Exception as e:
        logger.error(f"Add candidate failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to add candidate: {str(e)}")

@app.post("/rebuild-index")
async def rebuild_index(background_tasks: BackgroundTasks):
    """Rebuild candidate index (admin function)"""

    await recommendation_engine.rebuild_index(background_tasks)

    return {
        "success": True,
        "message": "Index rebuild started in background",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "models": {
            "bert": "available" if recommendation_engine.bert_model else "unavailable",
            "faiss_index": "available" if recommendation_engine.candidate_index else "unavailable"
        },
        "total_candidates": recommendation_engine.candidate_index.ntotal if recommendation_engine.candidate_index else 0,
        "metadata_entries": len(recommendation_engine.candidate_metadata)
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