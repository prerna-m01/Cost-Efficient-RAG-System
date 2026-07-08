from dotenv import load_dotenv
import os

loaded = load_dotenv()

print(f".env loaded: {loaded}")
print(f"API Key: {os.getenv('OPENAI_API_KEY')}")
print(f"Model: {os.getenv('OPENAI_MODEL')}")