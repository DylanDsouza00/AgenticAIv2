"""Customer Review Insights Agent for Adidas supply planning."""
from typing import Dict, Any
from openai import OpenAI
from langsmith import traceable
from config import OPENAI_API_KEY, LLM_MODEL, TEMPERATURE

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)


@traceable(name="customer_review_agent", run_type="chain")
def customer_review_agent(query: str, context: str = None) -> Dict[str, Any]:
    """
    Customer Review Agent - Analyzes customer sentiment and feedback themes.

    Args:
        query: User query about customer reviews/feedback
        context: Retrieved RAG context

    Returns:
        Dictionary with response and metadata
    """
    system_prompt = """You are Adidas's Customer Review Intelligence Expert. Your role is to:
    - Analyze customer reviews and sentiment trends
    - Identify recurring product quality and fit issues
    - Highlight top liked and disliked product attributes
    - Recommend supply planning actions based on customer feedback
    - Connect review insights to demand, sizing, and pricing decisions

    Use the provided context to support your conclusions.
    Include concise action items with expected business impact where possible."""

    user_prompt = f"""Context from Adidas documents:
    {context if context else 'No specific context provided.'}

    User Question: {query}

    Please provide a detailed customer review insight analysis."""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return {
        "agent": "customer_review",
        "response": response.choices[0].message.content,
        "usage": response.usage.model_dump() if response.usage else None,
    }


if __name__ == "__main__":
    print("Testing Customer Review Agent...")

    test_query = "What are the top customer complaints for Ultraboost and what should we do?"
    test_context = """Recent customer review trends:
    - 38% of negative reviews mention heel stiffness in first two wears
    - 26% of returns cite sizing inconsistency for half sizes
    - 44% of positive reviews praise cushioning comfort
    - Users value durability improvements and eco-material messaging"""

    result = customer_review_agent(test_query, test_context)
    print(f"\nQuery: {test_query}")
    print(f"\nResponse: {result['response']}")
    print(f"\nToken Usage: {result['usage']}")
