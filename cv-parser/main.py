#!/usr/bin/env python3
"""
CV Parser Service - Extracts information from CV documents
Supports PDF, DOCX, and image formats using OCR
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor

# FastAPI for the web service
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Document processing libraries
import pdfplumber
from docx import Document
import pytesseract
from PIL import Image
import cv2

# NLP and text processing
import re
from collections import Counter
import spacy
try:
    nlp = spacy.load("en_core_web_sm")
except:
    nlp = None

# Configuration
class Config:
    MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    SUPPORTED_FORMATS = {'.pdf', '.docx', '.jpg', '.jpeg', '.png'}

# Response models
class ParsedCV(BaseModel):
    fullName: str
    email: Optional[str]
    phone: Optional[str]
    address: Optional[str]
    skills: List[str]
    experience: List[Dict[str, Any]]
    education: List[Dict[str, Any]]
    languages: List[str]
    summary: str
    confidence: float

class ProcessingStatus(BaseModel):
    status: str
    progress: int
    message: str

# Initialize FastAPI app
app = FastAPI(
    title="CV Parser Service",
    description="AI-powered CV/Resume parsing service",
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

class CVParser:
    """Main CV parsing engine"""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=4)

    async def parse_cv(self, file_path: str, filename: str) -> ParsedCV:
        """Parse CV file and extract information"""

        def _parse_sync():
            try:
                # Determine file type and extract text
                file_ext = os.path.splitext(filename.lower())[1]

                if file_ext == '.pdf':
                    text = self._extract_pdf_text(file_path)
                elif file_ext == '.docx':
                    text = self._extract_docx_text(file_path)
                elif file_ext in ['.jpg', '.jpeg', '.png']:
                    text = self._extract_image_text(file_path)
                else:
                    raise ValueError(f"Unsupported file format: {file_ext}")

                # Process extracted text
                return self._process_text(text)

            except Exception as e:
                logger.error(f"Error parsing CV {filename}: {str(e)}")
                raise HTTPException(status_code=500, detail=f"Parsing failed: {str(e)}")

        # Run parsing in thread pool
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(self.executor, _parse_sync)

        return result

    def _extract_pdf_text(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logger.error(f"PDF extraction error: {str(e)}")
            raise ValueError("Failed to extract text from PDF")

        return text

    def _extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"DOCX extraction error: {str(e)}")
            raise ValueError("Failed to extract text from DOCX")

    def _extract_image_text(self, file_path: str) -> str:
        """Extract text from image using OCR"""
        try:
            # Read image
            image = cv2.imread(file_path)
            if image is None:
                raise ValueError("Could not read image file")

            # Preprocessing for better OCR results
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 3)

            # OCR
            text = pytesseract.image_to_string(gray)
            return text
        except Exception as e:
            logger.error(f"OCR extraction error: {str(e)}")
            raise ValueError("Failed to extract text from image")

    def _process_text(self, text: str) -> ParsedCV:
        """Process extracted text and extract structured information"""

        if not text or len(text.strip()) < 50:
            raise ValueError("Insufficient text content for parsing")

        # Clean and normalize text
        text = self._clean_text(text)

        # Extract basic information
        full_name = self._extract_name(text)
        email = self._extract_email(text)
        phone = self._extract_phone(text)
        address = self._extract_address(text)

        # Extract skills
        skills = self._extract_skills(text)

        # Extract experience (simplified)
        experience = self._extract_experience(text)

        # Extract education (simplified)
        education = self._extract_education(text)

        # Extract languages
        languages = self._extract_languages(text)

        # Generate summary
        summary = self._generate_summary(text)

        # Calculate confidence score
        confidence = self._calculate_confidence(text, {
            'name': full_name,
            'email': email,
            'phone': phone,
            'skills': skills
        })

        return ParsedCV(
            fullName=full_name or "Unknown",
            email=email,
            phone=phone,
            address=address,
            skills=skills,
            experience=experience,
            education=education,
            languages=languages,
            summary=summary,
            confidence=confidence
        )

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s@.-/+()]', ' ', text)
        return text.strip()

    def _extract_name(self, text: str) -> Optional[str]:
        """Extract full name from text"""
        # Look for patterns at the beginning of the text
        lines = text.split('\n')[:5]  # Check first 5 lines

        # Common name patterns
        name_patterns = [
            r'^([A-Z][a-z]+)\s+([A-Z][a-z]+)$',  # First Last
            r'^([A-Z][a-z]+)\s+([A-Z]\.?\s+)([A-Z][a-z]+)$',  # First M. Last
        ]

        for line in lines:
            line = line.strip()
            if len(line) > 5 and len(line) < 50:  # Reasonable name length
                for pattern in name_patterns:
                    match = re.match(pattern, line)
                    if match:
                        return line

        return None

    def _extract_email(self, text: str) -> Optional[str]:
        """Extract email address"""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        match = re.search(email_pattern, text)
        return match.group(0) if match else None

    def _extract_phone(self, text: str) -> Optional[str]:
        """Extract phone number"""
        # Vietnamese phone patterns
        phone_patterns = [
            r'\b(\+84|84|0)[3|5|7|8|9][0-9]{8}\b',  # Vietnamese mobile
            r'\b(\+84|84|0)[2][0-9]{8}\b',  # Vietnamese landline
            r'\b\d{3}-\d{3}-\d{4}\b',  # US format
        ]

        for pattern in phone_patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(0)

        return None

    def _extract_address(self, text: str) -> Optional[str]:
        """Extract address information"""
        # Look for common address keywords
        address_keywords = ['address', 'location', 'city', 'province', 'district']

        lines = text.split('\n')
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in address_keywords):
                return line.strip()

        return None

    def _extract_skills(self, text: str) -> List[str]:
        """Extract skills from text"""
        # Common technical and soft skills
        skill_keywords = [
            'javascript', 'python', 'java', 'c#', '.net', 'react', 'angular', 'vue',
            'node.js', 'express', 'django', 'flask', 'spring', 'laravel',
            'mysql', 'postgresql', 'mongodb', 'redis', 'docker', 'kubernetes',
            'aws', 'azure', 'gcp', 'leadership', 'management', 'communication',
            'project management', 'agile', 'scrum', 'teamwork', 'problem solving'
        ]

        found_skills = []
        text_lower = text.lower()

        for skill in skill_keywords:
            if skill.lower() in text_lower:
                found_skills.append(skill.title())

        # Remove duplicates while preserving order
        seen = set()
        unique_skills = []
        for skill in found_skills:
            if skill.lower() not in seen:
                seen.add(skill.lower())
                unique_skills.append(skill)

        return unique_skills[:20]  # Limit to top 20 skills

    def _extract_experience(self, text: str) -> List[Dict[str, Any]]:
        """Extract work experience (simplified)"""
        # This is a simplified implementation
        # In production, you would use more sophisticated NLP

        experience_sections = []
        lines = text.split('\n')

        for i, line in enumerate(lines):
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in ['experience', 'work history', 'employment']):
                # Found experience section
                section_text = '\n'.join(lines[i:i+10])  # Next 10 lines
                experience_sections.append({
                    'section': 'Experience',
                    'content': section_text[:500],  # Limit content length
                    'extracted_at': datetime.now().isoformat()
                })
                break

        return experience_sections

    def _extract_education(self, text: str) -> List[Dict[str, Any]]:
        """Extract education information (simplified)"""
        education_sections = []
        lines = text.split('\n')

        for i, line in enumerate(lines):
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in ['education', 'degree', 'university', 'college']):
                section_text = '\n'.join(lines[i:i+8])
                education_sections.append({
                    'section': 'Education',
                    'content': section_text[:300],
                    'extracted_at': datetime.now().isoformat()
                })
                break

        return education_sections

    def _extract_languages(self, text: str) -> List[str]:
        """Extract language information"""
        languages = []
        text_lower = text.lower()

        common_languages = [
            'vietnamese', 'english', 'chinese', 'japanese', 'korean',
            'french', 'german', 'spanish', 'russian', 'thai'
        ]

        for lang in common_languages:
            if lang in text_lower:
                languages.append(lang.title())

        return languages

    def _generate_summary(self, text: str) -> str:
        """Generate a brief summary of the CV"""
        # Simple summary based on first few sentences
        sentences = re.split(r'[.!?]+', text)
        summary_sentences = [s.strip() for s in sentences if len(s.strip()) > 20][:2]

        if summary_sentences:
            return '. '.join(summary_sentences) + '.'
        else:
            return "CV content extracted successfully."

    def _calculate_confidence(self, text: str, extracted_info: Dict) -> float:
        """Calculate confidence score for the extraction"""
        confidence = 0.5  # Base confidence

        # Increase confidence based on extracted information
        if extracted_info.get('email'):
            confidence += 0.2
        if extracted_info.get('phone'):
            confidence += 0.1
        if extracted_info.get('name'):
            confidence += 0.1
        if len(extracted_info.get('skills', [])) > 0:
            confidence += 0.1

        # Text length factor
        if len(text) > 1000:
            confidence += 0.1
        elif len(text) < 200:
            confidence -= 0.2

        return min(confidence, 1.0)

# Global parser instance
cv_parser = CVParser()

@app.get("/")
async def root():
    """Service health check"""
    return {
        "service": "CV Parser",
        "status": "running",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "services": {
            "ocr": "available" if pytesseract else "unavailable",
            "nlp": "available" if nlp else "unavailable"
        }
    }

@app.post("/parse", response_model=ParsedCV)
async def parse_cv_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Parse CV file and extract information"""

    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    file_ext = os.path.splitext(file.filename.lower())[1]
    if file_ext not in Config.SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Supported: {', '.join(Config.SUPPORTED_FORMATS)}"
        )

    # Validate file size
    file_size = 0
    content = await file.read()
    file_size = len(content)

    if file_size > Config.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {Config.MAX_FILE_SIZE // 1024 // 1024}MB"
        )

    # Save file temporarily
    temp_dir = "/tmp/cv_parser"
    os.makedirs(temp_dir, exist_ok=True)

    file_path = os.path.join(temp_dir, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}")

    try:
        with open(file_path, "wb") as buffer:
            buffer.write(content)

        # Parse CV
        result = await cv_parser.parse_cv(file_path, file.filename)

        return result

    except Exception as e:
        logger.error(f"Error processing file {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    finally:
        # Clean up temporary file
        if os.path.exists(file_path):
            os.remove(file_path)

@app.post("/parse/batch")
async def parse_cv_batch(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    """Parse multiple CV files in batch"""

    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 files per batch")

    results = []

    for file in files:
        try:
            # Reuse the single file parsing logic
            content = await file.read()

            # Create temporary file
            temp_dir = "/tmp/cv_parser"
            os.makedirs(temp_dir, exist_ok=True)
            file_path = os.path.join(temp_dir, f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}")

            with open(file_path, "wb") as buffer:
                buffer.write(content)

            # Parse
            result = await cv_parser.parse_cv(file_path, file.filename)
            results.append({
                "filename": file.filename,
                "status": "success",
                "data": result
            })

        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "error",
                "error": str(e)
            })

        finally:
            # Cleanup
            if 'file_path' in locals() and os.path.exists(file_path):
                os.remove(file_path)

    return {
        "total_files": len(files),
        "results": results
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