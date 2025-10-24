#!/usr/bin/env python3
"""
Job-Candidate Matching Service
Uses AI/ML to match candidates with job vacancies based on skills, experience, and preferences
"""

import os
import json
import logging
import asyncio
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from dataclasses import dataclass
from enum import Enum

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import spacy
import re

# FastAPI
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Elasticsearch for advanced search
from elasticsearch import Elasticsearch, exceptions

# Configuration
class Config:
    ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    MODEL_CACHE_TTL = 3600  # 1 hour
    MAX_CANDIDATES_RETURN = 50

# Data models
class MatchScore(Enum):
    EXCELLENT = "excellent"  # 90-100%
    VERY_GOOD = "very_good"  # 75-89%
    GOOD = "good"           # 60-74%
    FAIR = "fair"           # 40-59%
    POOR = "poor"           # 0-39%

@dataclass
class CandidateProfile:
    id: str
    full_name: str
    skills: List[str]
    experience_years: int
    education_level: str
    location: str
    expected_salary: float
    summary: str

@dataclass
class JobRequirement:
    id: str
    title: str
    description: str
    required_skills: List[str]
    experience_years: int
    education_level: str
    location: str
    salary_min: float
    salary_max: float

@dataclass
class MatchResult:
    candidate_id: str
    job_id: str
    overall_score: float
    score_category: MatchScore
    skill_match_score: float
    experience_match_score: float
    location_match_score: float
    salary_match_score: float
    education_match_score: float
    explanation: str

# Request/Response models
class MatchingRequest(BaseModel):
    candidate_profile: Dict[str, Any]
    job_requirements: Dict[str, Any]
    location: str
    weights: Optional[Dict[str, float]] = None

class MatchingResponse(BaseModel):
    matches: List[Dict[str, Any]]
    total_candidates: int
    processing_time_ms: int
    algorithm_version: str

class BulkMatchingRequest(BaseModel):
    candidates: List[Dict[str, Any]]
    job_requirements: Dict[str, Any]
    limit: Optional[int] = 20

# Initialize FastAPI app
app = FastAPI(
    title="Job Matcher Service",
    description="AI-powered job-candidate matching engine",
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

class JobMatcher:
    """AI-powered job matching engine"""

    def __init__(self):
        self.nlp = None
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.skill_vectorizer = TfidfVectorizer(max_features=500)
        self.scaler = MinMaxScaler()

        # Try to load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            logger.warning("spaCy model not available. Some features will be limited.")

        # Initialize Elasticsearch
        self.es = None
        try:
            self.es = Elasticsearch([Config.ELASTICSEARCH_URL])
            if not self.es.ping():
                logger.warning("Elasticsearch not available")
                self.es = None
        except:
            logger.warning("Elasticsearch not available")

        # Cache for computed similarities
        self._similarity_cache = {}

    def calculate_match_score(self, candidate: CandidateProfile, job: JobRequirement,
                            weights: Dict[str, float] = None) -> MatchResult:
        """Calculate comprehensive match score between candidate and job"""

        # Default weights if not provided
        if weights is None:
            weights = {
                'skills': 0.35,
                'experience': 0.25,
                'location': 0.15,
                'salary': 0.15,
                'education': 0.10
            }

        # Calculate individual scores
        skill_score = self._calculate_skill_match(candidate.skills, job.required_skills)
        experience_score = self._calculate_experience_match(candidate.experience_years, job.experience_years)
        location_score = self._calculate_location_match(candidate.location, job.location)
        salary_score = self._calculate_salary_match(candidate.expected_salary, job.salary_min, job.salary_max)
        education_score = self._calculate_education_match(candidate.education_level, job.education_level)

        # Calculate weighted overall score
        overall_score = (
            skill_score * weights['skills'] +
            experience_score * weights['experience'] +
            location_score * weights['location'] +
            salary_score * weights['salary'] +
            education_score * weights['education']
        )

        # Determine score category
        score_category = self._get_score_category(overall_score)

        # Generate explanation
        explanation = self._generate_match_explanation(
            candidate, job, skill_score, experience_score, location_score, overall_score
        )

        return MatchResult(
            candidate_id=candidate.id,
            job_id=job.id,
            overall_score=round(overall_score, 3),
            score_category=score_category,
            skill_match_score=round(skill_score, 3),
            experience_match_score=round(experience_score, 3),
            location_match_score=round(location_score, 3),
            salary_match_score=round(salary_score, 3),
            education_match_score=round(education_score, 3),
            explanation=explanation
        )

    def _calculate_skill_match(self, candidate_skills: List[str], job_skills: List[str]) -> float:
        """Calculate skill matching score using TF-IDF and cosine similarity"""

        if not candidate_skills or not job_skills:
            return 0.0

        # Create text representations
        candidate_text = ' '.join(candidate_skills).lower()
        job_text = ' '.join(job_skills).lower()

        if not candidate_text or not job_text:
            return 0.0

        # Use pre-trained vectorizer or create new one
        try:
            # Fit vectorizer on combined text
            combined_text = [candidate_text, job_text]
            tfidf_matrix = self.skill_vectorizer.fit_transform(combined_text)

            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

            return float(similarity)

        except Exception as e:
            logger.error(f"Error calculating skill match: {str(e)}")

            # Fallback: simple overlap calculation
            candidate_set = set(candidate_skills)
            job_set = set(job_skills)

            if not job_set:
                return 0.0

            overlap = len(candidate_set.intersection(job_set))
            return overlap / len(job_set)

    def _calculate_experience_match(self, candidate_exp: int, job_exp: int) -> float:
        """Calculate experience matching score"""

        if job_exp == 0:
            return 1.0  # No experience requirement

        if candidate_exp >= job_exp:
            # Perfect match or overqualified
            return min(1.0, 1.0 + (candidate_exp - job_exp) * 0.1)
        else:
            # Under qualified - linear scale
            return candidate_exp / job_exp

    def _calculate_location_match(self, candidate_location: str, job_location: str) -> float:
        """Calculate location matching score"""

        if not candidate_location or not job_location:
            return 0.5  # Neutral score if location data missing

        # Normalize locations (remove special characters, lowercase)
        candidate_norm = self._normalize_location(candidate_location)
        job_norm = self._normalize_location(job_location)

        # Exact match
        if candidate_norm == job_norm:
            return 1.0

        # Check if one contains the other (district/city matching)
        if candidate_norm in job_norm or job_norm in candidate_norm:
            return 0.8

        # For Vietnamese locations, check province matching
        candidate_province = self._extract_province(candidate_location)
        job_province = self._extract_province(job_location)

        if candidate_province and job_province:
            if candidate_province == job_province:
                return 0.6

        return 0.2  # Low score for different locations

    def _calculate_salary_match(self, candidate_salary: float, job_min: float, job_max: float) -> float:
        """Calculate salary compatibility score"""

        if not candidate_salary or not job_min or not job_max:
            return 0.5  # Neutral if salary data missing

        # Candidate expects salary within job range
        if job_min <= candidate_salary <= job_max:
            # Perfect match - score based on how close to midpoint
            midpoint = (job_min + job_max) / 2
            distance_from_mid = abs(candidate_salary - midpoint)
            max_distance = (job_max - job_min) / 2

            if max_distance == 0:
                return 1.0

            return 1.0 - (distance_from_mid / max_distance) * 0.2

        # Candidate expects less than minimum
        elif candidate_salary < job_min:
            # Still acceptable but less ideal
            ratio = candidate_salary / job_min
            return min(0.9, ratio + 0.1)

        # Candidate expects more than maximum
        else:
            # Over budget - poor match
            ratio = job_max / candidate_salary
            return max(0.1, ratio - 0.2)

    def _calculate_education_match(self, candidate_edu: str, job_edu: str) -> float:
        """Calculate education level matching score"""

        if not candidate_edu or not job_edu:
            return 0.5  # Neutral if education data missing

        # Education level hierarchy
        edu_levels = {
            'high_school': 1,
            'vocational': 2,
            'associate': 3,
            'bachelor': 4,
            'master': 5,
            'doctorate': 6,
            'phd': 6
        }

        candidate_level = edu_levels.get(candidate_edu.lower(), 2)
        job_level = edu_levels.get(job_edu.lower(), 2)

        if candidate_level >= job_level:
            # Candidate meets or exceeds requirement
            return min(1.0, 0.8 + (candidate_level - job_level) * 0.1)
        else:
            # Candidate under qualified
            return candidate_level / job_level

    def _get_score_category(self, score: float) -> MatchScore:
        """Convert numerical score to category"""

        if score >= 0.9:
            return MatchScore.EXCELLENT
        elif score >= 0.75:
            return MatchScore.VERY_GOOD
        elif score >= 0.6:
            return MatchScore.GOOD
        elif score >= 0.4:
            return MatchScore.FAIR
        else:
            return MatchScore.POOR

    def _normalize_location(self, location: str) -> str:
        """Normalize location string for comparison"""

        # Remove special characters and extra spaces
        normalized = re.sub(r'[^\w\s]', ' ', location)
        normalized = re.sub(r'\s+', ' ', normalized).strip().lower()

        # Common Vietnamese location abbreviations
        abbreviations = {
            'hcm': 'ho chi minh',
            'hanoi': 'ha noi',
            'dn': 'da nang',
            'ct': 'can tho'
        }

        for abbr, full in abbreviations.items():
            normalized = normalized.replace(abbr, full)

        return normalized

    def _extract_province(self, location: str) -> Optional[str]:
        """Extract province from Vietnamese address"""

        # Common Vietnamese provinces
        provinces = [
            'an giang', 'ba ria vung tau', 'bac giang', 'bac kan', 'bac lieu',
            'bac ninh', 'ben tre', 'binh dinh', 'binh duong', 'binh phuoc',
            'binh thuan', 'ca mau', 'can tho', 'cao bang', 'da nang',
            'dak lak', 'dak nong', 'dien bien', 'dong nai', 'dong thap',
            'gia lai', 'ha giang', 'ha nam', 'ha noi', 'ha tinh', 'hai duong',
            'hai phong', 'hau giang', 'hoa binh', 'hung yen', 'khanh hoa',
            'kien giang', 'kon tum', 'lai chau', 'lam dong', 'lang son',
            'lao cai', 'long an', 'nam dinh', 'nghe an', 'ninh binh',
            'ninh thuan', 'phu tho', 'phu yen', 'quang binh', 'quang nam',
            'quang ngai', 'quang ninh', 'quang tri', 'soc trang', 'son la',
            'tay ninh', 'thai binh', 'thai nguyen', 'thanh hoa', 'thua thien hue',
            'tien giang', 'tra vinh', 'tuyen quang', 'vinh long', 'vinh phuc',
            'yen bai', 'ho chi minh'
        ]

        location_lower = location.lower()
        for province in provinces:
            if province in location_lower:
                return province

        return None

    def _generate_match_explanation(self, candidate: CandidateProfile, job: JobRequirement,
                                  skill_score: float, exp_score: float, loc_score: float,
                                  overall_score: float) -> str:
        """Generate human-readable explanation for the match"""

        explanations = []

        # Skill explanation
        if skill_score >= 0.8:
            explanations.append(f"Excellent skill match ({skill_score:.1%}) with job requirements")
        elif skill_score >= 0.6:
            explanations.append(f"Good skill alignment ({skill_score:.1%}) with position needs")
        else:
            explanations.append(f"Limited skill overlap ({skill_score:.1%}) - may need training")

        # Experience explanation
        if exp_score >= 1.0:
            explanations.append(f"Experience level ({candidate.experience_years} years) meets or exceeds requirement ({job.experience_years} years)")
        elif exp_score >= 0.8:
            explanations.append(f"Experience level ({candidate.experience_years} years) is close to requirement ({job.experience_years} years)")
        else:
            explanations.append(f"Experience level ({candidate.experience_years} years) is below requirement ({job.experience_years} years)")

        # Location explanation
        if loc_score >= 0.8:
            explanations.append("Location is a good match for this position")
        elif loc_score >= 0.5:
            explanations.append("Location is acceptable with some commute considerations")
        else:
            explanations.append("Location may require relocation or longer commute")

        # Overall assessment
        if overall_score >= 0.8:
            explanations.append("Strong overall match - highly recommended")
        elif overall_score >= 0.6:
            explanations.append("Good overall match - worth considering")
        else:
            explanations.append("Moderate match - review carefully before proceeding")

        return ". ".join(explanations)

# Global matcher instance
job_matcher = JobMatcher()

@app.get("/")
async def root():
    """Service health check"""
    return {
        "service": "Job Matcher",
        "status": "running",
        "version": "1.0.0",
        "features": ["skill_matching", "experience_analysis", "location_scoring"],
        "timestamp": datetime.now().isoformat()
    }

@app.post("/match", response_model=MatchingResponse)
async def match_candidate_to_job(request: MatchingRequest):
    """Match a single candidate to job requirements"""

    start_time = datetime.now()

    try:
        # Convert request data to internal models
        candidate = CandidateProfile(
            id=request.candidate_profile.get('id', ''),
            full_name=request.candidate_profile.get('fullName', ''),
            skills=request.candidate_profile.get('skills', []),
            experience_years=request.candidate_profile.get('experienceYears', 0),
            education_level=request.candidate_profile.get('educationLevel', ''),
            location=request.candidate_profile.get('address', ''),
            expected_salary=request.candidate_profile.get('expectedSalary', 0),
            summary=request.candidate_profile.get('summary', '')
        )

        job = JobRequirement(
            id=request.job_requirements.get('id', ''),
            title=request.job_requirements.get('title', ''),
            description=request.job_requirements.get('description', ''),
            required_skills=request.job_requirements.get('requiredSkills', []),
            experience_years=request.job_requirements.get('experienceYears', 0),
            education_level=request.job_requirements.get('educationLevel', ''),
            location=request.location,
            salary_min=request.job_requirements.get('salaryMin', 0),
            salary_max=request.job_requirements.get('salaryMax', 0)
        )

        # Calculate match score
        match_result = job_matcher.calculate_match_score(candidate, job, request.weights)

        # Convert to response format
        response_data = {
            "candidate_id": match_result.candidate_id,
            "job_id": match_result.job_id,
            "overall_score": match_result.overall_score,
            "score_category": match_result.score_category.value,
            "skill_match_score": match_result.skill_match_score,
            "experience_match_score": match_result.experience_match_score,
            "location_match_score": match_result.location_match_score,
            "salary_match_score": match_result.salary_match_score,
            "education_match_score": match_result.education_match_score,
            "explanation": match_result.explanation,
            "candidate_name": candidate.full_name,
            "job_title": job.title
        }

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        return MatchingResponse(
            matches=[response_data],
            total_candidates=1,
            processing_time_ms=int(processing_time),
            algorithm_version="1.0.0"
        )

    except Exception as e:
        logger.error(f"Error in match calculation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Matching failed: {str(e)}")

@app.post("/match/bulk")
async def match_candidates_bulk(request: BulkMatchingRequest):
    """Match multiple candidates to job requirements"""

    start_time = datetime.now()

    try:
        job = JobRequirement(
            id=request.job_requirements.get('id', ''),
            title=request.job_requirements.get('title', ''),
            description=request.job_requirements.get('description', ''),
            required_skills=request.job_requirements.get('requiredSkills', []),
            experience_years=request.job_requirements.get('experienceYears', 0),
            education_level=request.job_requirements.get('educationLevel', ''),
            location=request.job_requirements.get('location', ''),
            salary_min=request.job_requirements.get('salaryMin', 0),
            salary_max=request.job_requirements.get('salaryMax', 0)
        )

        matches = []
        for candidate_data in request.candidates:
            candidate = CandidateProfile(
                id=candidate_data.get('id', ''),
                full_name=candidate_data.get('fullName', ''),
                skills=candidate_data.get('skills', []),
                experience_years=candidate_data.get('experienceYears', 0),
                education_level=candidate_data.get('educationLevel', ''),
                location=candidate_data.get('address', ''),
                expected_salary=candidate_data.get('expectedSalary', 0),
                summary=candidate_data.get('summary', '')
            )

            match_result = job_matcher.calculate_match_score(candidate, job)

            # Only include matches above a certain threshold
            if match_result.overall_score >= 0.3:  # Configurable threshold
                matches.append({
                    "candidate_id": match_result.candidate_id,
                    "job_id": match_result.job_id,
                    "overall_score": match_result.overall_score,
                    "score_category": match_result.score_category.value,
                    "skill_match_score": match_result.skill_match_score,
                    "experience_match_score": match_result.experience_match_score,
                    "location_match_score": match_result.location_match_score,
                    "salary_match_score": match_result.salary_match_score,
                    "education_match_score": match_result.education_match_score,
                    "explanation": match_result.explanation,
                    "candidate_name": candidate.full_name,
                    "job_title": job.title
                })

        # Sort by overall score (descending)
        matches.sort(key=lambda x: x["overall_score"], reverse=True)

        # Limit results
        limit = min(request.limit or 20, Config.MAX_CANDIDATES_RETURN)
        top_matches = matches[:limit]

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        return MatchingResponse(
            matches=top_matches,
            total_candidates=len(request.candidates),
            processing_time_ms=int(processing_time),
            algorithm_version="1.0.0"
        )

    except Exception as e:
        logger.error(f"Error in bulk matching: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Bulk matching failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "services": {
            "elasticsearch": "available" if job_matcher.es else "unavailable",
            "nlp": "available" if job_matcher.nlp else "unavailable"
        },
        "cache_size": len(job_matcher._similarity_cache)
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