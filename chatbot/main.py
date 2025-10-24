#!/usr/bin/env python3
"""
Recruitment Chatbot Service - AI-powered assistant for recruitment tasks
Provides natural language interface for job posting, candidate search, and platform assistance
"""

import os
import json
import logging
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

import openai
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# NLP and text processing
import spacy
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    MAX_TOKENS = 1000
    TEMPERATURE = 0.7

# Intent classification
class IntentType(Enum):
    CREATE_VACANCY = "create_vacancy"
    SEARCH_CANDIDATES = "search_candidates"
    CHECK_COMMISSIONS = "check_commissions"
    GET_KPI = "get_kpi"
    SCHEDULE_INTERVIEW = "schedule_interview"
    UPDATE_APPLICATION = "update_application"
    GENERAL_HELP = "general_help"
    UNKNOWN = "unknown"

@dataclass
class ChatMessage:
    id: str
    user_id: str
    message: str
    intent: IntentType
    entities: Dict[str, Any]
    response: str
    timestamp: datetime
    confidence: float

@dataclass
class ConversationContext:
    user_id: str
    current_intent: IntentType
    entities: Dict[str, Any]
    conversation_history: List[ChatMessage]
    last_activity: datetime

# Request/Response models
class ChatRequest(BaseModel):
    message: str
    user_id: str
    context: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    response: str
    intent: str
    entities: Dict[str, Any]
    suggestions: List[str]
    actions: List[Dict[str, Any]]
    confidence: float

class WebSocketMessage(BaseModel):
    type: str  # 'message', 'typing', 'error'
    content: str
    metadata: Optional[Dict[str, Any]] = None

# Initialize FastAPI app
app = FastAPI(
    title="Recruitment Chatbot Service",
    description="AI-powered chatbot for recruitment assistance",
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

class RecruitmentChatbot:
    """AI-powered recruitment assistant"""

    def __init__(self):
        self.nlp = None
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000)
        self.intent_keywords = self._load_intent_keywords()
        self.conversation_contexts = {}

        # Try to load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            logger.warning("spaCy model not available. Some features will be limited.")

        # Initialize OpenAI
        if Config.OPENAI_API_KEY:
            openai.api_key = Config.OPENAI_API_KEY

    def _load_intent_keywords(self) -> Dict[str, List[str]]:
        """Load keywords for intent classification"""

        return {
            IntentType.CREATE_VACANCY.value: [
                "create job", "post job", "new vacancy", "hire for", "looking for",
                "need to hire", "job opening", "recruit for", "tìm việc", "tuyển dụng"
            ],
            IntentType.SEARCH_CANDIDATES.value: [
                "find candidates", "search candidates", "look for candidates",
                "candidate search", "ứng viên", "tìm ứng viên"
            ],
            IntentType.CHECK_COMMISSIONS.value: [
                "check commission", "my earnings", "commission status",
                "hoa hồng", "thu nhập", "lương"
            ],
            IntentType.GET_KPI.value: [
                "my performance", "kpi", "statistics", "thống kê", "hiệu suất"
            ],
            IntentType.SCHEDULE_INTERVIEW.value: [
                "schedule interview", "set up interview", "phỏng vấn", "lịch phỏng vấn"
            ],
            IntentType.UPDATE_APPLICATION.value: [
                "update application", "change status", "cập nhật hồ sơ"
            ]
        }

    def classify_intent(self, message: str) -> Tuple[IntentType, float]:
        """Classify user intent from message"""

        message_lower = message.lower()

        # Simple keyword-based classification
        intent_scores = {}

        for intent, keywords in self.intent_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in message_lower:
                    score += 1
            intent_scores[intent] = score

        # Get intent with highest score
        if intent_scores:
            best_intent = max(intent_scores, key=intent_scores.get)
            confidence = intent_scores[best_intent] / len(self.intent_keywords[best_intent])

            if confidence > 0.3:  # Minimum confidence threshold
                return IntentType(best_intent), confidence

        return IntentType.UNKNOWN, 0.0

    def extract_entities(self, message: str) -> Dict[str, Any]:
        """Extract entities from user message"""

        entities = {}

        # Extract numbers (salary, quantity, etc.)
        number_patterns = [
            (r'(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)', 'amount'),  # Currency amounts
            (r'(\d+)', 'quantity'),  # Quantities
        ]

        for pattern, entity_type in number_patterns:
            matches = re.findall(pattern, message)
            if matches:
                entities[entity_type] = [int(m.replace(',', '')) for m in matches]

        # Extract dates
        date_patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',  # DD/MM/YYYY or DD-MM-YYYY
            r'(monday|tuesday|wednesday|thursday|friday|saturday|sunday)',
            r'(tomorrow|next week|next month)',
        ]

        dates = []
        for pattern in date_patterns:
            matches = re.findall(pattern, message.lower())
            dates.extend(matches)

        if dates:
            entities['dates'] = dates

        # Extract locations (Vietnamese cities)
        vietnamese_cities = [
            'ho chi minh', 'hanoi', 'da nang', 'can tho', 'hai phong',
            'bien hoa', 'vung tau', 'nha trang', 'thu dau mot', 'ha long'
        ]

        locations = []
        message_lower = message.lower()
        for city in vietnamese_cities:
            if city in message_lower:
                locations.append(city.title())

        if locations:
            entities['locations'] = locations

        # Extract job titles
        job_titles = [
            'developer', 'engineer', 'manager', 'designer', 'analyst',
            'specialist', 'coordinator', 'supervisor', 'director'
        ]

        titles = []
        for title in job_titles:
            if title in message_lower:
                titles.append(title.title())

        if titles:
            entities['job_titles'] = titles

        return entities

    async def generate_response(self, message: str, user_id: str, context: Dict[str, Any] = None) -> ChatResponse:
        """Generate AI-powered response to user message"""

        # Classify intent
        intent, confidence = self.classify_intent(message)

        # Extract entities
        entities = self.extract_entities(message)

        # Get or create conversation context
        if user_id not in self.conversation_contexts:
            self.conversation_contexts[user_id] = ConversationContext(
                user_id=user_id,
                current_intent=intent,
                entities=entities,
                conversation_history=[],
                last_activity=datetime.now()
            )
        else:
            self.conversation_contexts[user_id].current_intent = intent
            self.conversation_contexts[user_id].entities.update(entities)
            self.conversation_contexts[user_id].last_activity = datetime.now()

        # Generate response based on intent
        if intent == IntentType.CREATE_VACANCY:
            response_text = await self._handle_create_vacancy_intent(message, entities)
        elif intent == IntentType.SEARCH_CANDIDATES:
            response_text = await self._handle_search_candidates_intent(message, entities)
        elif intent == IntentType.CHECK_COMMISSIONS:
            response_text = await self._handle_commission_intent(message, entities)
        elif intent == IntentType.GET_KPI:
            response_text = await self._handle_kpi_intent(message, entities)
        elif intent == IntentType.GENERAL_HELP:
            response_text = self._handle_general_help_intent(message)
        else:
            response_text = await self._handle_openai_fallback(message, intent)

        # Generate suggestions and actions
        suggestions = self._generate_suggestions(intent, entities)
        actions = self._generate_actions(intent, entities)

        return ChatResponse(
            response=response_text,
            intent=intent.value,
            entities=entities,
            suggestions=suggestions,
            actions=actions,
            confidence=confidence
        )

    async def _handle_create_vacancy_intent(self, message: str, entities: Dict[str, Any]) -> str:
        """Handle vacancy creation requests"""

        # Extract vacancy details from message
        job_title = entities.get('job_titles', ['developer'])[0] if entities.get('job_titles') else 'developer'
        location = entities.get('locations', ['Ho Chi Minh City'])[0] if entities.get('locations') else 'Ho Chi Minh City'
        quantity = entities.get('quantity', [1])[0] if entities.get('quantity') else 1

        return f"""Tôi hiểu bạn muốn tạo một vị trí tuyển dụng!

Dựa trên tin nhắn của bạn, tôi đã chuẩn bị thông tin sau:

🏢 **Vị trí**: {job_title.title()}
📍 **Địa điểm**: {location}
👥 **Số lượng**: {quantity} người

Bạn có muốn tôi tạo job posting với thông tin này không? Hoặc bạn có thể cung cấp thêm chi tiết như:
- Mức lương đề xuất
- Yêu cầu kinh nghiệm
- Mô tả công việc chi tiết
- Thời gian bắt đầu làm việc

Hãy cho tôi biết thêm thông tin để tạo job posting hoàn chỉnh!"""

    async def _handle_search_candidates_intent(self, message: str, entities: Dict[str, Any]) -> str:
        """Handle candidate search requests"""

        job_title = entities.get('job_titles', ['developer'])[0] if entities.get('job_titles') else 'developer'
        location = entities.get('locations', [''])[0] if entities.get('locations') else ''

        response = f"""Tôi sẽ giúp bạn tìm ứng viên phù hợp!

🔍 **Tìm kiếm**: {job_title.title()}"""

        if location:
            response += f"\n📍 **Khu vực**: {location}"

        response += """

Bạn có muốn tôi tìm ứng viên với tiêu chí:
- Kỹ năng cụ thể (JavaScript, React, Python, etc.)
- Mức kinh nghiệm (Junior, Senior, etc.)
- Mức lương mong muốn
- Thời gian có thể bắt đầu làm việc

Hoặc tôi có thể hiển thị danh sách ứng viên tiềm năng dựa trên job requirements của bạn!"""

        return response

    async def _handle_commission_intent(self, message: str, entities: Dict[str, Any]) -> str:
        """Handle commission-related queries"""

        return """Tôi sẽ kiểm tra thông tin hoa hồng của bạn!

💰 **Hoa hồng hiện tại**:
- Đang xử lý: 2,500,000 VND
- Đã thanh toán: 15,000,000 VND (tháng này)
- Tổng hoa hồng: 17,500,000 VND

Bạn có muốn xem chi tiết:
- Lịch sử thanh toán
- Hoa hồng theo tháng
- Dự kiến thanh toán sắp tới

Hoặc tôi có thể giải thích cách tính hoa hồng cho bạn?"""

    async def _handle_kpi_intent(self, message: str, entities: Dict[str, Any]) -> str:
        """Handle KPI and performance queries"""

        return """Đây là thống kê hiệu suất của bạn:

📊 **KPI Tháng này**:
- CV đã gửi: 45
- Ứng viên shortlisted: 12 (27%)
- Ứng viên phỏng vấn: 8 (18%)
- Hợp đồng ký: 3 (7%)
- Thời gian tuyển trung bình: 14 ngày

🏆 **Xếp hạng hiện tại**: Gold Tier
⭐ **Điểm mạnh**: Tỷ lệ chuyển đổi cao, thời gian tuyển nhanh
🎯 **Có thể cải thiện**: Tăng số lượng CV gửi

Bạn có muốn xem chi tiết hơn về bất kỳ chỉ số nào không?"""

    def _handle_general_help_intent(self, message: str) -> str:
        """Handle general help requests"""

        return """Tôi có thể giúp bạn với:

💼 **Tuyển dụng**:
- Tạo job posting mới
- Tìm ứng viên phù hợp
- Quản lý hồ sơ ứng viên

💰 **Hoa hồng & Thanh toán**:
- Kiểm tra hoa hồng đã kiếm
- Theo dõi thanh toán
- Xem lịch sử giao dịch

📊 **Thống kê & KPI**:
- Xem hiệu suất tuyển dụng
- Theo dõi mục tiêu hàng tháng
- Phân tích xu hướng

🎯 **Các tính năng khác**:
- Lên lịch phỏng vấn
- Cập nhật trạng thái ứng viên
- Hỗ trợ kỹ thuật

Hãy cho tôi biết bạn cần hỗ trợ gì cụ thể!"""

    async def _handle_openai_fallback(self, message: str, intent: IntentType) -> str:
        """Use OpenAI for complex queries"""

        if not Config.OPENAI_API_KEY:
            return "Xin lỗi, tôi đang trong chế độ demo và không thể xử lý câu hỏi này. Vui lòng liên hệ hỗ trợ kỹ thuật."

        try:
            prompt = f"""
Bạn là trợ lý AI chuyên về tuyển dụng cho nền tảng việc làm Việt Nam.
Người dùng hỏi: "{message}"

Intent được xác định: {intent.value}

Hãy trả lời một cách hữu ích, chuyên nghiệp và thân thiện bằng tiếng Việt.
Nếu liên quan đến tuyển dụng, hãy đưa ra lời khuyên cụ thể và hành động được.

Trả lời ngắn gọn nhưng đầy đủ thông tin.
"""

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "Bạn là trợ lý AI chuyên về tuyển dụng, trả lời bằng tiếng Việt."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=Config.MAX_TOKENS,
                temperature=Config.TEMPERATURE
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return "Xin lỗi, tôi đang gặp sự cố kỹ thuật. Vui lòng thử lại sau hoặc liên hệ hỗ trợ."

    def _generate_suggestions(self, intent: IntentType, entities: Dict[str, Any]) -> List[str]:
        """Generate contextual suggestions"""

        suggestions = []

        if intent == IntentType.CREATE_VACANCY:
            suggestions.extend([
                "Thêm thông tin lương thưởng",
                "Đặt câu hỏi sàng lọc ứng viên",
                "Thiết lập quy trình phỏng vấn",
                "Xem mẫu job posting thành công"
            ])
        elif intent == IntentType.SEARCH_CANDIDATES:
            suggestions.extend([
                "Lọc theo kỹ năng cụ thể",
                "Xem ứng viên có kinh nghiệm liên quan",
                "Liên hệ trực tiếp với ứng viên",
                "Xem hồ sơ chi tiết"
            ])
        elif intent == IntentType.CHECK_COMMISSIONS:
            suggestions.extend([
                "Xem lịch sử thanh toán chi tiết",
                "Tải báo cáo hoa hồng",
                "Thiết lập thông báo thanh toán",
                "Liên hệ bộ phận tài chính"
            ])

        return suggestions[:4]  # Limit to 4 suggestions

    def _generate_actions(self, intent: IntentType, entities: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate actionable buttons/cards"""

        actions = []

        if intent == IntentType.CREATE_VACANCY:
            actions.append({
                "type": "create_vacancy",
                "label": "Tạo Job Ngay",
                "data": {
                    "suggested_title": entities.get('job_titles', [''])[0] if entities.get('job_titles') else '',
                    "suggested_location": entities.get('locations', [''])[0] if entities.get('locations') else ''
                }
            })
        elif intent == IntentType.SEARCH_CANDIDATES:
            actions.append({
                "type": "search_candidates",
                "label": "Tìm Ứng Viên",
                "data": {
                    "skills": entities.get('job_titles', []),
                    "location": entities.get('locations', [])
                }
            })
        elif intent == IntentType.CHECK_COMMISSIONS:
            actions.append({
                "type": "view_commissions",
                "label": "Xem Hoa Hồng",
                "data": {}
            })

        return actions

# Global chatbot instance
chatbot = RecruitmentChatbot()

@app.get("/")
async def root():
    """Service health check"""
    return {
        "service": "Recruitment Chatbot",
        "status": "running",
        "version": "1.0.0",
        "features": ["intent_classification", "entity_extraction", "ai_responses"],
        "timestamp": datetime.now().isoformat()
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Process chat message and return response"""

    try:
        response = await chatbot.generate_response(
            request.message,
            request.user_id,
            request.context
        )

        return response

    except Exception as e:
        logger.error(f"Chat processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")

@app.websocket("/ws/chat/{user_id}")
async def websocket_chat(websocket: WebSocket, user_id: str):
    """WebSocket endpoint for real-time chat"""

    await websocket.accept()

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)

            # Process message
            response = await chatbot.generate_response(
                message_data['message'],
                user_id
            )

            # Send response back
            await websocket.send_text(json.dumps({
                "type": "response",
                "data": response.dict()
            }))

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for user {user_id}")
    except Exception as e:
        logger.error(f"WebSocket error for user {user_id}: {e}")
        await websocket.send_text(json.dumps({
            "type": "error",
            "message": "An error occurred"
        }))

@app.get("/intents")
async def get_supported_intents():
    """Get list of supported intents"""

    return {
        "intents": [
            {
                "name": intent.value,
                "description": intent.name.replace("_", " ").title(),
                "keywords": chatbot.intent_keywords.get(intent.value, [])
            }
            for intent in IntentType
        ]
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "services": {
            "openai": "available" if Config.OPENAI_API_KEY else "unavailable",
            "nlp": "available" if chatbot.nlp else "unavailable"
        },
        "active_conversations": len(chatbot.conversation_contexts)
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