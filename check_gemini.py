"""
Quick test: does our API key work for both the LLM and embeddings?
Run with:  python check_gemini.py
"""

from google import genai

import config


def main():
    config.validate_config()
    client = genai.Client(api_key=config.GEMINI_API_KEY)

    # Test 1: can the LLM answer?
    print(f"Testing LLM model: {config.LLM_MODEL}")
    try:
        response = client.models.generate_content(
            model=config.LLM_MODEL,
            contents="Reply with exactly these words: Connection OK",
        )
        print("LLM replied:", response.text)
    except Exception as error:
        print("LLM test FAILED:", error)
        print("\nFlash models available for your key:")
        for model in client.models.list():
            if "flash" in model.name:
                print("  ", model.name)

    # Test 2: can we create an embedding?
    print(f"\nTesting embedding model: {config.EMBEDDING_MODEL}")
    try:
        result = client.models.embed_content(
            model=config.EMBEDDING_MODEL,
            contents="What is the company leave policy?",
        )
        vector = result.embeddings[0].values
        print("Embedding created. Length of the vector:", len(vector))
        print("First 5 numbers:", vector[:5])
    except Exception as error:
        print("Embedding test FAILED:", error)


if __name__ == "__main__":
    main()