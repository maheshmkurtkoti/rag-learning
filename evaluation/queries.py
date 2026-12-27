"""Evaluation questions for ADAS semantic retrieval."""

EVALUATION_QUERIES = [
    {
        "query": "Why is time synchronization important for sensor fusion?",
        "expected_text": "Time synchronization between sensors",
    },
    {
        "query": "How does radar estimate the movement of nearby vehicles?",
        "expected_text": "Radar measures the distance and relative velocity",
    },
    {
        "query": "Why are Kalman filters used in ADAS?",
        "expected_text": "Kalman filters and extended Kalman filters",
    },
    {
        "query": "What are the limitations of camera perception?",
        "expected_text": "Camera performance may degrade",
    },
    {
        "query": "How does automatic emergency braking prevent collisions?",
        "expected_text": "Automatic Emergency Braking is an active safety function",
    },
    {
        "query": "Why are coordinate transformations necessary?",
        "expected_text": "Coordinate transformations are used",
    },
]
