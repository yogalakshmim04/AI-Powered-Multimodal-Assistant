
import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    print("Tavily API key not found!")
else:
    try:
        client = TavilyClient(api_key=api_key)

        response = client.search(
            query="Latest artificial intelligence news",
            topic="news",
            time_range="week",
            max_results=5
        )

        print("Tavily API Connected Successfully!")

        for result in response["results"]:
            print("\nTitle:", result["title"])
            print("URL:", result["url"])
            print("Content:", result["content"])

    except Exception as e:
        print("Tavily Error:", e)
