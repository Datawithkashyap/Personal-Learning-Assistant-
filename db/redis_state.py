import json
import os
import time
from dotenv import load_dotenv
import redis

load_dotenv()
r = redis.from_url(os.getenv("REDIS_URL"), decode_responses=True)

SESSION_TTL_SECONDS = 7200  # 2 hours


def get_session_state(session_id: str) -> dict:
    key = f"session:{session_id}:state"
    raw = r.get(key)
    if not raw:
        return {"hint_level": 0, "active_concept_id": None, "turn_history": []}
    return json.loads(raw)


def save_session_state(session_id: str, state: dict) -> None:
    key = f"session:{session_id}:state"
    r.set(key, json.dumps(state), ex=SESSION_TTL_SECONDS)


def increment_hint_level(session_id: str) -> int:
    state = get_session_state(session_id)
    state["hint_level"] = min(state.get("hint_level", 0) + 1, 3)
    save_session_state(session_id, state)
    return state["hint_level"]


def check_rate_limit(user_id: str, max_requests: int = 30, window_seconds: int = 60) -> bool:
    """Sliding-window rate limiter. Returns True if allowed, False if throttled."""
    key = f"ratelimit:{user_id}:turns"
    now = time.time()
    window_start = now - window_seconds

    pipe = r.pipeline()
    pipe.zremrangebyscore(key, 0, window_start)
    pipe.zadd(key, {str(now): now})
    pipe.zcard(key)
    pipe.expire(key, window_seconds)
    _, _, count, _ = pipe.execute()

    return count <= max_requests
